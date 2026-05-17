import os
import argparse
import random
import copy
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from collections.abc import Mapping

from models.backbone import Model
from tools.exp import evaluate_synset
from data_provider.data_factory import data_provider
from tools.utils import set_seed
from tools.reparam_module import ReparamModule

from tools.data_generator import ForecastDataGenerator

import warnings

warnings.filterwarnings("ignore", category=DeprecationWarning)

visible_count = torch.cuda.device_count()
if visible_count <= 1:
    selected_device = "cuda:0"
else:
    selected_device = "cuda:1" if visible_count > 3 else "cuda:0"
os.environ["CUDA_VISIBLE_DEVICES"] = "0" if visible_count <= 1 else "0,1,2,3,4"


def flatten_params(param_list):
    return torch.cat([p.reshape(-1) for p in param_list], 0)


def set_return_symbol_flag(model, flag):
    for m in model.modules():
        if hasattr(m, "return_symbol"):
            setattr(m, "return_symbol", flag)

def main(args):
    print("Hyper-parameters: \n", args.__dict__)
    device = torch.device("cuda" if torch.cuda.is_available() and args.use_gpu else "cpu")
    args.device = device
    track_gpu = device.type == "cuda"
    gpu_peak_record = 0.0
    if track_gpu:
        torch.cuda.reset_peak_memory_stats(device)

    set_seed(args.random_seed)

    train_data, train_loader = data_provider(args, flag='train')
    test_data, test_loader = data_provider(args, flag='test')

    print(">>> Checking Data Normalization...")
    if hasattr(train_data, 'data_x'):
        raw_data = train_data.data_x
        if isinstance(raw_data, np.ndarray):
            true_series_raw = torch.from_numpy(raw_data).float().to(device)
        else:
            true_series_raw = raw_data.float().to(device)
    else:
        raise ValueError("Cannot access raw data via train_data.data_x.")

    mean_val = torch.mean(true_series_raw)
    std_val = torch.std(true_series_raw)
    print(f"Original Data Stat: Mean={mean_val.item():.4f}, Std={std_val.item():.4f}")

    true_series = true_series_raw.transpose(0, 1).unsqueeze(1)

    args.save_path = 'save_models/{}_{}_{}'.format(args.model, args.data_name, args.pred_len)
    if not os.path.exists(args.save_path):
        os.makedirs(args.save_path)

    criterion = nn.MSELoss().to(device)

    expert_dir = os.path.join(args.buffer_path, args.data_name + '_' + str(args.pred_len), args.model)
    print("Expert Dir: {}".format(expert_dir))

    if args.load_all:
        buffer = []
        n = 0
        while os.path.exists(os.path.join(expert_dir, "replay_buffer_{}.pt".format(n))):
            buffer = buffer + torch.load(os.path.join(expert_dir, "replay_buffer_{}.pt".format(n)))
            n += 1
        if n == 0:
            raise AssertionError("No buffers detected at {}".format(expert_dir))
    else:
        expert_files = []
        n = 0
        while os.path.exists(os.path.join(expert_dir, "replay_buffer_{}.pt".format(n))):
            expert_files.append(os.path.join(expert_dir, "replay_buffer_{}.pt".format(n)))
            n += 1
        if n == 0:
            raise AssertionError("No buffers detected at {}".format(expert_dir))

        file_idx = 0
        expert_idx = 0
        random.shuffle(expert_files)
        print("Number of expert files: {}".format(len(expert_files)))

        buffer = torch.load(expert_files[file_idx])
        if args.max_experts is not None:
            buffer = buffer[:args.max_experts]
        random.shuffle(buffer)

    generator = ForecastDataGenerator(true_series=true_series, args=args, device=device, inter_step=4)

    C, _, dist_L = generator.feat_syn.shape
    print(f"Initializing continuous synthetic feature via ForecastDataGenerator. "
          f"Shape: [C={C}, 1, L={dist_L}]")

    feat_syn_init = generator.feat_syn.detach().clone()
    syn_lr = torch.tensor(args.lr_teacher, device=device)  # Inner loop LR

    eval_it_pool = np.arange(0, args.Iteration + 1, args.eval_it).tolist()
    best_MAE = 1e9
    best_MSE = 1e9
    eps = 1e-6

    for it in range(0, args.Iteration + 1):
        save_npy = False
        syn_X_total, syn_Y_total = generator.get_synthetic_dataset()

        if it in eval_it_pool:
            print('-----------------------')
            print(f"Evaluation Iteration: {it}")
            eval_net = Model(args).to(device)
            _, _, mae, mse = evaluate_synset(eval_net, syn_X_total.detach(), syn_Y_total.detach(), test_loader, args)
            print(f"[EVAL] MAE = {mae:.4f}, MSE = {mse:.4f}")
            if track_gpu:
                current_peak = torch.cuda.max_memory_allocated(device) / (1024 ** 2)
                gpu_peak_record = max(gpu_peak_record, current_peak)
                print(f"[GPU] Peak Memory: {current_peak:.2f} MB (record {gpu_peak_record:.2f} MB)")

            if mae < best_MAE:
                best_MAE = mae
                best_MSE = mse
                print(f"*** New Best! MAE: {mae:.4f}, MSE: {mse:.4f} ***")
                save_npy = True
        
            if save_npy:
                with torch.no_grad():
                    generator.save_syn(args.save_path, 'best')
                    print("Synthetic Training Epoch : {}, Saved Best!".format(it))

            del eval_net
            torch.cuda.empty_cache()
        
        if it == args.Iteration:
            break

        if args.load_all:
            expert_trajectory = buffer[np.random.randint(0, len(buffer))]
        else:
            expert_trajectory = buffer[expert_idx]
            expert_idx += 1
            if expert_idx == len(buffer):
                expert_idx = 0
                file_idx += 1
                if file_idx == len(expert_files):
                    file_idx = 0
                    random.shuffle(expert_files)
                print("loading file {}".format(expert_files[file_idx]))
                if args.max_files != 1:
                    del buffer
                buffer = torch.load(expert_files[file_idx])
                if args.max_experts is not None:
                    buffer = buffer[:args.max_experts]
                random.shuffle(buffer)

        generator.feat_syn.requires_grad = True

        start_epoch = np.random.randint(0, args.max_start_epoch + 1 - args.expert_epochs)
        target_epoch = start_epoch + args.expert_epochs

        starting_params_list = expert_trajectory[start_epoch]
        target_params_list = expert_trajectory[target_epoch]

        starting_params_vec = flatten_params([p.data.to(device) for p in starting_params_list])
        target_params_vec = flatten_params([p.data.to(device) for p in target_params_list])


        with torch.no_grad():
            param_dist = F.mse_loss(starting_params_vec, target_params_vec, reduction="sum")

        student_net = Model(args).to(device)
        student_net = ReparamModule(student_net)
        student_net.train()
        num_params = sum([np.prod(p.size()) for p in student_net.parameters()])

        student_params = starting_params_vec.detach().clone().requires_grad_(True)

        total_syn = syn_X_total.shape[0]
        batch_syn = min(args.batch_syn, total_syn)

        for step in range(args.syn_steps):
            idx = torch.randperm(total_syn, device=device)[:batch_syn]
            syn_X_batch = syn_X_total[idx]  # [B, L, C]
            syn_Y_batch = syn_Y_total[idx]  # [B, L, C]

            with torch.no_grad():
                target_Y_pred = student_net(syn_X_batch, flat_param=target_params_vec)

            syn_Y_mixed = syn_Y_batch * args.alpha + target_Y_pred * (1 - args.alpha)

            y_pred = student_net(syn_X_batch, flat_param=student_params)

            syn_loss = criterion(y_pred, syn_Y_mixed)

            grad = torch.autograd.grad(syn_loss, student_params, create_graph=True)[0]
            student_params = student_params - syn_lr * grad

        param_loss = F.mse_loss(student_params, target_params_vec, reduction="sum")
        param_loss = param_loss / num_params
        param_dist = param_dist / num_params
        param_loss = param_loss / param_dist

        freq_loss = torch.tensor(0.0, device=device)
        symbol_loss = torch.tensor(0.0, device=device)

        idx_eval = torch.randperm(total_syn, device=device)[:batch_syn]
        syn_X_eval = syn_X_total[idx_eval]

        set_return_symbol_flag(student_net, True)

        student_out = student_net(syn_X_eval, flat_param=student_params)
        if isinstance(student_out, tuple):
            y_student, symbol_logits_s = student_out
        else:
            y_student, symbol_logits_s = student_out, None

        with torch.no_grad():
            teacher_out = student_net(syn_X_eval, flat_param=target_params_vec)
            if isinstance(teacher_out, tuple):
                y_teacher, symbol_logits_t = teacher_out
            else:
                y_teacher, symbol_logits_t = teacher_out, None

        set_return_symbol_flag(student_net, False)

        f_dim = -1 if args.features == 'MS' else 0
        y_student = y_student[:, -args.pred_len:, f_dim:]
        y_teacher = y_teacher[:, -args.pred_len:, f_dim:]

        m_s = y_student.mean(dim=1, keepdim=True)
        s_s = y_student.std(dim=1, keepdim=True) + eps
        y_student_norm = (y_student - m_s) / s_s

        m_e = y_teacher.mean(dim=1, keepdim=True).detach()
        s_e = y_teacher.std(dim=1, keepdim=True).detach() + eps
        y_teacher_norm = (y_teacher.detach() - m_e) / s_e

        xs_fft = torch.fft.rfft(y_student_norm, dim=1)
        xe_fft = torch.fft.rfft(y_teacher_norm, dim=1)
        freq_loss = F.mse_loss(xs_fft.real, xe_fft.real) + F.mse_loss(xs_fft.imag, xe_fft.imag)

        if (symbol_logits_s is not None) and (symbol_logits_t is not None):
            T = 1
            teacher_prob = F.softmax(symbol_logits_t / T, dim=-1).detach()
            student_logprob = F.log_softmax(symbol_logits_s / T, dim=-1)
            symbol_loss = F.kl_div(student_logprob, teacher_prob, reduction='batchmean') * (T * T)

        lambda_freq = 0.001
        lambda_symbol = 100

        progress = it / args.Iteration
        decay = (1 - progress) ** 2
        lambda_freq_curr = lambda_freq * decay
        lambda_symbol_curr = lambda_symbol * decay

        loss = (
                param_loss
                + lambda_freq_curr * freq_loss
                + lambda_symbol_curr * symbol_loss
        )

        generator.optimizer_feat.zero_grad()
        loss.backward()
        generator.optimizer_feat.step()

        if (it + 1) % 1 == 0:
            with torch.no_grad():
                change_mag = (generator.feat_syn - feat_syn_init).norm().item()
            print(
                f"Iter: {it}, "
                f"TotalLoss: {loss.item():.4f}, "
                f"ParamLoss: {param_loss.item():.4f}, "
                f"FreqLoss: {lambda_freq_curr * freq_loss.item():.4f}, "
                f"SymLoss: {lambda_symbol_curr * symbol_loss.item():.4f}, "
                f"FeatChange: {change_mag:.4f}"
            )

    print("\n============== Final Results ==============")
    print(f"Best MAE: {best_MAE:.4f}, Best MSE: {best_MSE:.4f}")
    if track_gpu:
        print(f"GPU Peak Memory Record: {gpu_peak_record:.2f} MB")


def str2bool(v):
    if isinstance(v, bool):
        return v
    v = v.lower()
    if v in ("yes", "true", "t", "1", "y"):
        return True
    if v in ("no", "false", "f", "0", "n"):
        return False
    raise argparse.ArgumentTypeError(f"Boolean value expected, got: {v}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Parameter Processing for Time-series Forecast Distillation")

    parser.add_argument("--eval_it", type=int, default=50, help="how often to evaluate")
    parser.add_argument("--epoch_eval_train", type=int, default=30, help="epochs to train a net with synthetic data")
    parser.add_argument("--Iteration", type=int, default=1000, help="how many distillation steps to perform")

    parser.add_argument("--lr_ts", type=float, default=0.1, help="learning rate for updating synthetic data")
    parser.add_argument("--lr_teacher", type=float, default=0.001, help="inner lr (kept for backward compat)")
    parser.add_argument("--lr_train_syn", type=float, default=0.001, help="learning rate for training with synthetic data")
    parser.add_argument("--buffer_path", type=str, default="./buffers", help="buffer path")
    parser.add_argument("--condensation_ratio", type=float, default=0.01, help="ratio for condensation")
    parser.add_argument("--multistep", type=int, default=1, help="how many trajectory pairs to use per distill it")
    parser.add_argument("--alpha", type=float, default=0.2, help="weight for soft label blending")

    parser.add_argument("--expert_epochs", type=int, default=2, help="how many expert epochs the target params are")
    parser.add_argument("--syn_steps", type=int, default=20, help="how many steps to take on synthetic data")
    parser.add_argument("--max_start_epoch", type=int, default=10, help="max epoch we can start at")
    parser.add_argument(
        "--num_pairs", type=int, default=4, help="how many (start_epoch, target_epoch) trajectory pairs per distill it"
    )

    parser.add_argument(
        "--framework",
        type=str,
        default="MTT",
        help="which backbone to use for meta-update, options: [MTT, PP, TESLA]",
    )
    parser.add_argument("--batch_syn", type=int, default=64, help="batch size for synthetic data sampling")
    parser.add_argument(
        "--load_all", default=False, action="store_true", help="only use if you can fit all expert trajectories into RAM"
    )

    parser.add_argument("--no_aug", type=bool, default=False, help="turn off data augmentation during distillation")

    parser.add_argument("--texture", action="store_true", help="(unused in forecast) for compatibility only")
    parser.add_argument("--epochs", type=int, default=1, help="how many epochs on real data")

    parser.add_argument(
        "--max_files",
        type=int,
        default=5,
        help="number of expert files to read (leave as None unless doing ablations)",
    )
    parser.add_argument(
        "--max_experts",
        type=int,
        default=None,
        help="number of experts to read per file (leave as None unless doing ablations)",
    )

    parser.add_argument("--force_save", action="store_true", help="this will save images for 50ipc")

    parser.add_argument("--random_seed", type=int, default=42, help="random seed")

    parser.add_argument("--is_training", type=int, default=1, help="status")
    parser.add_argument("--model_id", type=str, default="test", help="model id")
    parser.add_argument("--model", type=str, default="TSTPatch")
    parser.add_argument("--task_name", type=str, default="long_term_forecast", help="task name")

    # data loader
    parser.add_argument("--data", type=str, default="ETTh1", help="dataset type")
    parser.add_argument("--data_name", type=str, default="ETTh1")
    parser.add_argument("--root_path", type=str, default="./dataset/", help="root path of the data file")
    parser.add_argument("--data_path", type=str, default="ETTh1.csv", help="data file")
    parser.add_argument(
        "--features",
        type=str,
        default="M",
        help="forecasting task, options:[M, S, MS]; "
             "M:multivariate predict multivariate, "
             "S:univariate predict univariate, "
             "MS:multivariate predict univariate",
    )
    parser.add_argument("--target", type=str, default="OT", help="target feature in S or MS task")
    parser.add_argument(
        "--freq",
        type=str,
        default="h",
        help="freq for time features encoding, options:"
             "[s:secondly, t:minutely, h:hourly, d:daily, "
             "b:business days, w:weekly, m:monthly], "
             "you can also use more detailed freq like 15min or 3h",
    )
    parser.add_argument("--checkpoints", type=str, default="./checkpoints/", help="location of model checkpoints")

    # forecasting task
    parser.add_argument("--seq_len", type=int, default=96, help="input sequence length")
    parser.add_argument("--label_len", type=int, default=48, help="start token length")
    parser.add_argument("--pred_len", type=int, default=96, help="prediction sequence length")

    # synthetic data size
    parser.add_argument("--N_syn", type=int, default=96, help="number of synthetic windows (for synthetic dataset)")

    # PatchTST
    parser.add_argument("--fc_dropout", type=float, default=0.05, help="fully connected dropout")
    parser.add_argument("--head_dropout", type=float, default=0.0, help="head dropout")
    parser.add_argument("--patch_len", type=int, default=16, help="patch length")
    parser.add_argument("--stride", type=int, default=8, help="stride")
    parser.add_argument("--padding_patch", default="end", help="None: None; end: padding on the end")
    parser.add_argument("--revin", type=int, default=1, help="RevIN; True 1 False 0")
    parser.add_argument("--affine", type=int, default=0, help="RevIN-affine; True 1 False 0")
    parser.add_argument("--subtract_last", type=int, default=0, help="0: subtract mean; 1: subtract last")
    parser.add_argument("--decomposition", type=int, default=1, help="decomposition; True 1 False 0")
    parser.add_argument('--decomp_type', type=str, default='both', help='none, trend, season')
    parser.add_argument("--kernel_size", type=int, default=25, help="decomposition-kernel")
    parser.add_argument("--individual", type=int, default=0, help="individual head; True 1 False 0")

    # Formers
    parser.add_argument(
        "--embed_type",
        type=int,
        default=0,
        help="0: default 1: value embedding + temporal embedding + positional embedding "
             "2: value embedding + temporal embedding 3: value embedding + positional embedding "
             "4: value embedding",
    )
    parser.add_argument("--enc_in", type=int, default=7, help="encoder input size")
    parser.add_argument("--dec_in", type=int, default=7, help="decoder input size")
    parser.add_argument("--c_out", type=int, default=7, help="output size")
    parser.add_argument("--d_model", type=int, default=512, help="dimension of model")
    parser.add_argument("--n_heads", type=int, default=8, help="num of heads")
    parser.add_argument("--e_layers", type=int, default=2, help="num of encoder layers")
    parser.add_argument("--d_layers", type=int, default=1, help="num of decoder layers")
    parser.add_argument("--d_ff", type=int, default=256, help="dimension of fcn")
    parser.add_argument("--moving_avg", type=int, default=25, help="window size of moving average")
    parser.add_argument("--factor", type=int, default=1, help="attn factor")
    parser.add_argument(
        "--distil",
        action="store_false",
        help="whether to use distilling in encoder, using this argument means not using distilling",
        default=True,
    )
    parser.add_argument("--dropout", type=float, default=0.05, help="dropout")
    parser.add_argument("--embed", type=str, default="timeF", help="time features encoding, options:[timeF, fixed, learned]")
    parser.add_argument("--activation", type=str, default="gelu", help="activation")
    parser.add_argument("--output_attention", action="store_true", help="whether to output attention in encoder")
    parser.add_argument("--do_predict", action="store_true", help="whether to predict unseen future data")

    # optimization
    parser.add_argument("--num_workers", type=int, default=4, help="data loader num workers")
    parser.add_argument("--itr", type=int, default=2, help="experiments times")
    parser.add_argument("--train_epochs", type=int, default=50, help="train epochs")
    parser.add_argument("--batch_size", type=int, default=32, help="batch size of train input data")
    parser.add_argument("--patience", type=int, default=100, help="early stopping patience")
    parser.add_argument("--learning_rate", type=float, default=1e-4, help="optimizer learning rate")
    parser.add_argument("--des", type=str, default="test", help="exp description")
    parser.add_argument("--lradj", type=str, default="type3", help="adjust learning rate")
    parser.add_argument("--pct_start", type=float, default=0.3, help="pct_start")
    parser.add_argument("--use_amp", action="store_true", help="use automatic mixed precision training", default=False)

    # GPU
    parser.add_argument("--use_gpu", type=bool, default=True, help="use gpu")
    parser.add_argument("--gpu", type=int, default=0, help="gpu")
    parser.add_argument("--use_multi_gpu", action="store_true", help="use multiple gpus", default=False)
    parser.add_argument("--devices", type=str, default="cuda:0", help="device ids of multiple gpus")
    parser.add_argument("--test_flop", action="store_true", default=False, help="See process/tools for usage")

    # ablation
    parser.add_argument('--use_multiscale', type=str2bool, default=True)
    parser.add_argument('--use_patch', type=str2bool, default=True)
    parser.add_argument('--use_freq', type=str2bool, default=True)
    parser.add_argument('--use_topo', type=str2bool, default=True)


    args = parser.parse_args()
    main(args)
