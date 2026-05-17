import os
import argparse
import random
import warnings

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from models.backbone import Model
from tools.exp import evaluate_synset
from data_provider.data_factory import data_provider
from tools.utils import set_seed
from tools.reparam_module import ReparamModule

# Use separate data generator class (AD)
from tools.data_generator import AnomalyDataGenerator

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


def _get_train_raw_series(train_data, device):
    if hasattr(train_data, "data_x"):
        raw = train_data.data_x
    elif hasattr(train_data, "train"):
        raw = train_data.train
    elif hasattr(train_data, "data"):
        raw = train_data.data
    else:
        raise ValueError("Cannot access raw data via train_data.data_x/train/data.")

    if isinstance(raw, np.ndarray):
        return torch.from_numpy(raw).float().to(device)
    if torch.is_tensor(raw):
        return raw.float().to(device)

    return torch.tensor(raw, dtype=torch.float32, device=device)


def main(args):
    print("Hyper-parameters: \n", args.__dict__)
    device = torch.device("cuda" if torch.cuda.is_available() and args.use_gpu else "cpu")
    args.device = device

    set_seed(args.random_seed)

    train_data, train_loader = data_provider(args, flag="train")
    test_data, test_loader = data_provider(args, flag="test")

    print(">>> Checking Data Normalization...")
    true_series_raw = _get_train_raw_series(train_data, device)  # [Total_L, C]
    mean_val = torch.mean(true_series_raw)
    std_val = torch.std(true_series_raw)
    print(f"Original Data Stat: Mean={mean_val.item():.4f}, Std={std_val.item():.4f}")

    true_series = true_series_raw.transpose(0, 1).unsqueeze(1)

    args.save_path = "save_models/{}_{}_ad".format(args.model, args.data_name)
    if not os.path.exists(args.save_path):
        os.makedirs(args.save_path)

    criterion = nn.MSELoss().to(device)

    expert_dir = os.path.join(args.buffer_path, args.data_name + "_" + str(args.seq_len), args.model)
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
            buffer = buffer[: args.max_experts]
        random.shuffle(buffer)

    generator = AnomalyDataGenerator(true_series=true_series, args=args, device=device, inter_step=4)

    C, _, dist_L = generator.feat_syn.shape
    print(
        f"Initializing continuous synthetic feature via AnomalyDataGenerator. "
        f"Shape: [C={C}, 1, L={dist_L}]"
    )

    feat_syn_init = generator.feat_syn.detach().clone()
    syn_lr = torch.tensor(args.lr_teacher, device=device)  # Inner loop LR

    eval_it_pool = np.arange(0, args.Iteration + 1, args.eval_it).tolist()
    best_f1 = -1.0
    best_precision = -1.0
    best_recall = -1.0
    eps = 1e-6

    for it in range(0, args.Iteration + 1):
        save_npy = False
        syn_X_total, syn_Y_total = generator.get_synthetic_dataset()

        if it in eval_it_pool:
            print("-----------------------")
            print(f"Evaluation Iteration: {it}")

            eval_net = Model(args).to(device)
            _, precision, recall, f1 = evaluate_synset(
                eval_net,
                syn_X_total.detach(),
                syn_Y_total.detach(),
                test_loader,
                args,
            )
            print(f"[EVAL] Precision={precision:.4f}, Recall={recall:.4f}, F1={f1:.4f}")

            if f1 > best_f1:
                best_f1, best_precision, best_recall = f1, precision, recall
                print(
                    f"*** New Best! Precision={precision:.4f}, "
                    f"Recall={recall:.4f}, F1={f1:.4f} ***"
                )
                save_npy = True

            if save_npy:
                with torch.no_grad():
                    generator.save_syn(args.save_path, "best")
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
                    buffer = buffer[: args.max_experts]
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

        for _ in range(args.syn_steps):
            idx = torch.randperm(total_syn, device=device)[:batch_syn]
            syn_X_batch = syn_X_total[idx].float()
            syn_Y_batch = syn_Y_total[idx].float()

            with torch.no_grad():
                t_out = student_net(syn_X_batch, flat_param=target_params_vec)
                target_recon = t_out[0] if isinstance(t_out, tuple) else t_out

            syn_Y_mixed = syn_Y_batch * args.alpha + target_recon * (1.0 - args.alpha)

            s_out = student_net(syn_X_batch, flat_param=student_params)
            student_recon = s_out[0] if isinstance(s_out, tuple) else s_out

            f_dim = -1 if args.features == "MS" else 0
            student_recon = student_recon[:, -args.seq_len :, f_dim:]
            y_tgt = syn_Y_mixed[:, -args.seq_len :, f_dim:]

            syn_loss = criterion(student_recon, y_tgt)

            grad = torch.autograd.grad(syn_loss, student_params, create_graph=True)[0]
            student_params = student_params - syn_lr * grad

        param_loss = F.mse_loss(student_params, target_params_vec, reduction="sum")
        param_loss = param_loss / num_params
        param_dist = param_dist / num_params
        param_loss = param_loss / (param_dist + eps)

        freq_loss = torch.tensor(0.0, device=device)
        symbol_loss = torch.tensor(0.0, device=device)

        idx_eval = torch.randperm(total_syn, device=device)[:batch_syn]
        syn_X_eval = syn_X_total[idx_eval].float()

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

        f_dim = -1 if args.features == "MS" else 0
        y_student = y_student[:, -args.seq_len :, f_dim:]
        y_teacher = y_teacher[:, -args.seq_len :, f_dim:]

        m_s = y_student.mean(dim=1, keepdim=True)
        s_s = y_student.std(dim=1, keepdim=True) + eps
        y_student_norm = (y_student - m_s) / s_s

        m_t = y_teacher.mean(dim=1, keepdim=True).detach()
        s_t = y_teacher.std(dim=1, keepdim=True).detach() + eps
        y_teacher_norm = (y_teacher.detach() - m_t) / s_t

        xs_fft = torch.fft.rfft(y_student_norm, dim=1)
        xt_fft = torch.fft.rfft(y_teacher_norm, dim=1)
        freq_loss = F.mse_loss(xs_fft.real, xt_fft.real) + F.mse_loss(xs_fft.imag, xt_fft.imag)

        if (symbol_logits_s is not None) and (symbol_logits_t is not None):
            T = getattr(args, "symbol_temp", getattr(args, "kd_T", 1.0))
            teacher_prob = F.softmax(symbol_logits_t / T, dim=-1).detach()
            student_logprob = F.log_softmax(symbol_logits_s / T, dim=-1)
            symbol_loss = F.kl_div(student_logprob, teacher_prob, reduction="batchmean") * (T * T)

        progress = it / float(args.Iteration)
        decay = (1.0 - progress) ** 2
        lambda_freq_curr = args.lambda_freq * decay
        lambda_symbol_curr = args.lambda_symbol * decay

        loss = param_loss + lambda_freq_curr * freq_loss + lambda_symbol_curr * symbol_loss

        generator.optimizer_feat.zero_grad()
        loss.backward()
        generator.optimizer_feat.step()

        if (it + 1) % 10 == 0:
            with torch.no_grad():
                change_mag = (generator.feat_syn - feat_syn_init).norm().item()
            print(
                f"Iter: {it}, "
                f"TotalLoss: {loss.item():.4f}, "
                f"ParamLoss: {param_loss.item():.4f}, "
                f"FreqLoss: {(lambda_freq_curr * freq_loss).item():.4f}, "
                f"SymLoss: {(lambda_symbol_curr * symbol_loss).item():.4f}, "
                f"FeatChange: {change_mag:.4f}"
            )

    print("\n============== Final Results (Anomaly Detection) ==============")
    print(f"Best Precision={best_precision:.4f}, Best Recall={best_recall:.4f}, Best F1={best_f1:.4f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Parameter Processing for Anomaly Detection Distillation")

    # distillation schedule / eval
    parser.add_argument("--eval_it", type=int, default=50, help="how often to evaluate (by iterations)")
    parser.add_argument("--epoch_eval_train", type=int, default=10, help="epochs to train eval model on synthetic data")
    parser.add_argument("--Iteration", type=int, default=1000, help="how many distillation steps to perform")

    # learning rates
    parser.add_argument("--lr_ts", type=float, default=0.1, help="learning rate for updating synthetic data")
    parser.add_argument("--lr_teacher", type=float, default=1e-3, help="inner-loop synthetic learning rate")
    parser.add_argument("--lr_train_syn", type=float, default=1e-4, help="learning rate for training with synthetic data")

    # buffer / experts
    parser.add_argument("--buffer_path", type=str, default="./buffers", help="buffer path from buffer_ad.py")
    parser.add_argument("--condensation_ratio", type=float, default=0.01, help="ratio for condensation (unused here)")
    parser.add_argument("--multistep", type=int, default=1, help="(compat) how many trajectory pairs to use per it")
    parser.add_argument("--alpha", type=float, default=0.2, help="soft label mixing weight")

    parser.add_argument("--expert_epochs", type=int, default=3, help="how many expert epochs the target params are apart")
    parser.add_argument("--syn_steps", type=int, default=20, help="how many gradient steps on synthetic data per pair")
    parser.add_argument("--max_start_epoch", type=int, default=25, help="max epoch index to start from")
    parser.add_argument("--num_pairs", type=int, default=4, help="(compat) num of (start,target) pairs per iter")

    parser.add_argument(
        "--framework",
        type=str,
        default="MTT",
        help="(compat) which backbone to use for meta-update, options: [MTT, PP, TESLA]",
    )

    # batching / loading
    parser.add_argument("--batch_syn", type=int, default=100, help="batch size for synthetic data sampling")
    parser.add_argument("--load_all", action="store_true", default=False, help="load all buffer files into RAM")
    parser.add_argument("--max_files", type=int, default=5, help="max number of expert files to use")
    parser.add_argument("--max_experts", type=int, default=None, help="max number of experts per file")

    # augmentation flag (compat)
    parser.add_argument("--no_aug", type=bool, default=False, help="(compat) turn off data augmentation")

    # randomness
    parser.add_argument("--random_seed", type=int, default=42, help="random seed")

    # synthetic dataset size (keep AD naming; also accept forecast-style --N_syn)
    parser.add_argument("--N_synthetic", type=int, default=96, help="number of synthetic sequences to keep")
    parser.add_argument("--N_syn", dest="N_synthetic", type=int, default=96, help="alias of --N_synthetic")
    parser.add_argument("--batch_size_sys", type=int, default=64, help="batch size for synthetic data loader")

    # distillation weights
    parser.add_argument("--lambda_freq", type=float, default=0.005, help="weight for frequency-domain distillation loss")
    parser.add_argument("--lambda_symbol", type=float, default=5.0, help="weight for symbol KL distillation loss")
    parser.add_argument("--symbol_temp", type=float, default=1.0, help="temperature for symbol KL (if logits exist)")
    parser.add_argument("--aug_noise", type=float, default=0.01, help="std of Gaussian noise for augmentation")

    # basic config
    parser.add_argument("--is_training", type=int, default=1, help="status")
    parser.add_argument("--model_id", type=str, default="ad", help="model id")
    parser.add_argument("--model", type=str, default="TSTPatch", help="backbone model name")
    parser.add_argument("--task_name", type=str, default="anomaly_detection", help="task name")

    # data loader
    parser.add_argument("--data", type=str, default="ETTh1", help="dataset type")
    parser.add_argument("--data_name", type=str, default="ETTh1")
    parser.add_argument("--root_path", type=str, default="./dataset/", help="root path of the data file")
    parser.add_argument("--data_path", type=str, default="ETTh1.csv", help="data file")
    parser.add_argument(
        "--features",
        type=str,
        default="M",
        help="M:multivariate, S:univariate, MS:multivariate->univariate",
    )
    parser.add_argument("--target", type=str, default="OT", help="target feature in S or MS task")
    parser.add_argument("--freq", type=str, default="h", help="time feature freq")
    parser.add_argument("--checkpoints", type=str, default="./checkpoints/", help="location of checkpoints")

    # sequence lengths (AD uses seq_len; keep label_len/pred_len for compatibility)
    parser.add_argument("--seq_len", type=int, default=96, help="input sequence length")
    parser.add_argument("--label_len", type=int, default=48, help="(unused)")
    parser.add_argument("--pred_len", type=int, default=96, help="(unused in AD, kept for compatibility)")

    # anomaly detection
    parser.add_argument("--anomaly_ratio", type=float, default=1, help="anomaly ratio for AD tasks")

    # PatchTST / Transformer config
    parser.add_argument("--fc_dropout", type=float, default=0.05)
    parser.add_argument("--head_dropout", type=float, default=0.0)
    parser.add_argument("--patch_len", type=int, default=16)
    parser.add_argument("--stride", type=int, default=8)
    parser.add_argument("--padding_patch", default="end")
    parser.add_argument("--revin", type=int, default=1)
    parser.add_argument("--affine", type=int, default=0)
    parser.add_argument("--subtract_last", type=int, default=0)
    parser.add_argument("--decomposition", type=int, default=1)
    parser.add_argument("--decomp_type", type=str, default="both")
    parser.add_argument("--use_freq", type=bool, default=True)
    parser.add_argument("--kernel_size", type=int, default=25)
    parser.add_argument("--individual", type=int, default=0)

    parser.add_argument("--embed_type", type=int, default=0)
    parser.add_argument("--enc_in", type=int, default=7)
    parser.add_argument("--dec_in", type=int, default=7)
    parser.add_argument("--c_out", type=int, default=7)
    parser.add_argument("--d_model", type=int, default=512)
    parser.add_argument("--n_heads", type=int, default=8)
    parser.add_argument("--e_layers", type=int, default=2)
    parser.add_argument("--d_layers", type=int, default=1)
    parser.add_argument("--d_ff", type=int, default=256)
    parser.add_argument("--moving_avg", type=int, default=25)
    parser.add_argument("--factor", type=int, default=1)
    parser.add_argument("--dropout", type=float, default=0.05)
    parser.add_argument("--embed", type=str, default="timeF")
    parser.add_argument("--activation", type=str, default="gelu")
    parser.add_argument("--output_attention", action="store_true")
    parser.add_argument("--do_predict", action="store_true")

    # optimization
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--itr", type=int, default=2)
    parser.add_argument("--train_epochs", type=int, default=50)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--patience", type=int, default=100)
    parser.add_argument("--learning_rate", type=float, default=1e-4)
    parser.add_argument("--des", type=str, default="distill_ad")
    parser.add_argument("--lradj", type=str, default="type3")
    parser.add_argument("--pct_start", type=float, default=0.3)
    parser.add_argument("--use_amp", action="store_true", default=False)

    # GPU
    parser.add_argument("--use_gpu", type=bool, default=True)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--use_multi_gpu", action="store_true", default=False)
    parser.add_argument("--devices", type=str, default="cuda:0")
    parser.add_argument("--test_flop", action="store_true", default=False)

    args = parser.parse_args()
    main(args)
