import os
import argparse
import torch
import torch.nn as nn
import time
import numpy as np
from tools.utils import set_seed
from models.backbone import Model
from data_provider.data_factory import data_provider
from tools.exp import model_train_forecast, model_test_forecast
import warnings

visible_count = torch.cuda.device_count()
if visible_count <= 1:
    selected_device = 'cuda:0'
else:
    selected_device = 'cuda:4' if visible_count > 3 else 'cuda:0'

os.environ['CUDA_VISIBLE_DEVICES'] = '0' if visible_count <= 1 else '0,1,2,3,4'
warnings.filterwarnings("ignore", category=DeprecationWarning)


def main(args):
    args.device = selected_device if torch.cuda.is_available() else "cpu"
    args.gpu = 0 if args.device == "cuda:0" else 4
    args.devices = args.device

    save_dir = os.path.join(args.buffer_path, args.data_name + "_" + str(args.pred_len))
    save_dir = os.path.join(save_dir, args.model)
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)
    print("Replay buffer will be saved to:", save_dir)

    train_data, train_loader = data_provider(args, flag="train")
    test_data, test_loader = data_provider(args, flag="test")

    criterion = nn.MSELoss().to(args.device)
    print("Task: Forecasting -> Using MSELoss")

    train_epochs = args.train_epochs

    trajectories = []  # list[list[state_dict]]

    best_mae, best_mse, best_rmse = float("inf"), float("inf"), float("inf")

    for it in range(args.num_experts):
        print(f"\n================== Expert {it + 1} / {args.num_experts} ==================")
        set_seed(args.seed + it)

        teacher_net = Model(args).to(args.device)
        teacher_net.train()
        # teacher_optim = torch.optim.AdamW(teacher_net.parameters(), lr=args.lr_teacher, weight_decay=0.01)
        teacher_optim = torch.optim.SGD(teacher_net.parameters(), lr=args.lr_teacher, momentum=args.mom, weight_decay=args.l2)

        teacher_net.return_symbol = True

        timestamps = []
        timestamps.append([p.detach().cpu() for p in teacher_net.parameters()])

        start_time = time.time()
        for e in range(train_epochs):
            avg_epoch_loss = model_train_forecast(args, teacher_net, teacher_optim, criterion, train_loader, e,
                                         use_symbol_loss=True, lambda_symbol=0.1)
            print(
                f"[Expert {it+1}] Epoch {e + 1}/{train_epochs} | "
                f"train_loss={avg_epoch_loss:.6f}"
            )

            if (e + 1) % args.eval_interval == 0:
                prev_flag = getattr(teacher_net, 'return_symbol', False)
                teacher_net.return_symbol = False

                total_loss, mae, mse, rmse = model_test_forecast(
                    args, teacher_net, teacher_optim, criterion, test_loader
                )
                print(
                    f"[Expert {it+1}] Eval @ epoch {e + 1}: MAE={mae:.4f}, MSE={mse:.4f}, RMSE={rmse:.4f}"
                )
                best_mae = min(best_mae, mae)
                best_mse = min(best_mse, mse)
                best_rmse = min(best_rmse, rmse)

                teacher_net.return_symbol = prev_flag

            timestamps.append([p.detach().cpu() for p in teacher_net.parameters()])

        end_time = time.time()
        print(
            f"[Expert {it+1}] Training finished in {end_time - start_time:.2f} seconds. "
            f"Snapshot length = {len(timestamps)}"
        )

        trajectories.append(timestamps)

        if len(trajectories) == args.save_interval:
            n = 0
            while os.path.exists(os.path.join(save_dir, f"replay_buffer_{n}.pt")):
                n += 1
            file_path = os.path.join(save_dir, f"replay_buffer_{n}.pt")
            print(f"Saving {file_path}")
            torch.save(trajectories, file_path)
            trajectories = []

    if len(trajectories) > 0:
        n = 0
        while os.path.exists(os.path.join(save_dir, f"replay_buffer_{n}.pt")):
            n += 1
        file_path = os.path.join(save_dir, f"replay_buffer_{n}.pt")
        print(f"Saving remaining trajectories to {file_path}")
        torch.save(trajectories, file_path)

    print("\n=== Final Best Results ===")
    print(
        f"Best Test MAE: {best_mae:.4f}\t"
        f"Best Test MSE: {best_mse:.4f}\t"
        f"Best Test RMSE: {best_rmse:.4f}"
    )


def str2bool(v):
    if isinstance(v, bool):
        return v
    v = v.lower()
    if v in ("yes", "true", "t", "1", "y"):
        return True
    if v in ("no", "false", "f", "0", "n"):
        return False
    raise argparse.ArgumentTypeError(f"Boolean value expected, got: {v}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Parameter Processing')
    parser.add_argument('--num_experts', type=int, default=10, help='training iterations')
    parser.add_argument('--lr_teacher', type=float, default=0.001, help='learning rate for updating network parameters')
    parser.add_argument('--buffer_path', type=str, default='./buffers', help='buffer path')
    parser.add_argument('--decay', action='store_true')
    parser.add_argument('--mom', type=float, default=0.9, help='momentum')
    parser.add_argument('--l2', type=float, default=0, help='l2 regularization')
    parser.add_argument('--save_interval', type=int, default=2)
    parser.add_argument('--seed', type=int, default=42, help='random seed')
    parser.add_argument('--task_name', type=str, default='long_term_forecast', help='task name')
    parser.add_argument('--use_augmentation', type=bool, default=False, help='use data augmentation or not')
    parser.add_argument('--lambda_symbol_teacher', type=float, default=0.1, help='lambda_symbol_teacher')

    # basic config
    parser.add_argument('--is_training', type=int, default=1, help='status')
    parser.add_argument('--model_id', type=str, default='test', help='layers id')
    parser.add_argument('--model', type=str, default='TSTPatch')

    # data loader
    parser.add_argument('--data', type=str, default='custom', help='dataset type')
    parser.add_argument('--data_name', type=str, default='exchange')
    parser.add_argument('--root_path', type=str, default='./datasets/', help='root path of the data file')
    parser.add_argument('--data_path', type=str, default='exchange_rate/exchange_rate.csv', help='data file')
    parser.add_argument('--features', type=str, default='M',
                        help='forecasting task, options:[M, S, MS]; M:multivariate predict multivariate, S:univariate predict univariate, MS:multivariate predict univariate')
    parser.add_argument('--target', type=str, default='OT', help='target feature in S or MS task')
    parser.add_argument('--freq', type=str, default='d',
                        help='freq for time features encoding, options:[s:secondly, t:minutely, h:hourly, d:daily, b:business days, w:weekly, m:monthly], you can also use more detailed freq like 15min or 3h')
    parser.add_argument('--checkpoints', type=str, default='./checkpoints/', help='location of layers checkpoints')

    # forecasting task
    parser.add_argument('--seq_len', type=int, default=336, help='input sequence length')
    parser.add_argument('--label_len', type=int, default=48, help='start token length')
    parser.add_argument('--pred_len', type=int, default=96, help='prediction sequence length')

    # classification task
    # parser.add_argument('--num_classes', type=int, default=7, help='number of classes')

    # PatchTST
    parser.add_argument('--fc_dropout', type=float, default=0.05, help='fully connected dropout')
    parser.add_argument('--head_dropout', type=float, default=0.0, help='head dropout')
    parser.add_argument('--patch_len', type=int, default=16, help='patch length')
    parser.add_argument('--stride', type=int, default=8, help='stride')
    parser.add_argument('--padding_patch', default='end', help='None: None; end: padding on the end')
    parser.add_argument('--revin', type=int, default=1, help='RevIN; True 1 False 0')
    parser.add_argument('--affine', type=int, default=0, help='RevIN-affine; True 1 False 0')
    parser.add_argument('--subtract_last', type=int, default=0, help='0: subtract mean; 1: subtract last')
    parser.add_argument('--decomposition', type=int, default=1, help='decomposition; True 1 False 0')
    parser.add_argument('--decomp_type', type=str, default='both', help='none, trend, season')
    parser.add_argument('--kernel_size', type=int, default=25, help='decomposition-kernel')
    parser.add_argument('--individual', type=int, default=1, help='individual head; True 1 False 0')

    # Formers
    parser.add_argument('--embed_type', type=int, default=0,
                        help='0: default 1: value embedding + temporal embedding + positional embedding 2: value embedding + temporal embedding 3: value embedding + positional embedding 4: value embedding')
    parser.add_argument('--enc_in', type=int, default=8,
                        help='encoder input size')  # DLinear with --individual, use this hyperparameter as the number of channels
    parser.add_argument('--dec_in', type=int, default=8, help='decoder input size')
    parser.add_argument('--c_out', type=int, default=8, help='output size')
    parser.add_argument('--d_model', type=int, default=128, help='dimension of layers')
    parser.add_argument('--n_heads', type=int, default=16, help='num of heads')
    parser.add_argument('--e_layers', type=int, default=3, help='num of encoder layers')
    parser.add_argument('--d_layers', type=int, default=1, help='num of decoder layers')
    parser.add_argument('--d_ff', type=int, default=256, help='dimension of fcn')
    parser.add_argument('--moving_avg', type=int, default=25, help='window size of moving average')
    parser.add_argument('--factor', type=int, default=1, help='attn factor')
    parser.add_argument('--distill', action='store_false',
                        help='whether to use distilling in encoder, using this argument means not using distilling',
                        default=True)
    parser.add_argument('--dropout', type=float, default=0.05, help='dropout')
    parser.add_argument('--embed', type=str, default='timeF',
                        help='time features encoding, options:[timeF, fixed, learned]')
    parser.add_argument('--activation', type=str, default='gelu', help='activation')
    parser.add_argument('--output_attention', action='store_true', help='whether to output attention in ecoder')
    parser.add_argument('--do_predict', action='store_true', help='whether to predict unseen future data')

    # optimization
    parser.add_argument('--num_workers', type=int, default=16, help='data loader num workers')
    parser.add_argument('--itr', type=int, default=2, help='experiments times')
    parser.add_argument('--train_epochs', type=int, default=200, help='train epochs')
    parser.add_argument('--batch_size', type=int, default=256, help='batch size of train input data')
    parser.add_argument('--patience', type=int, default=10, help='early stopping patience')
    parser.add_argument('--learning_rate', type=float, default=0.0001, help='optimizer learning rate')
    parser.add_argument('--des', type=str, default='test', help='exp description')
    parser.add_argument('--loss', type=str, default='mse', help='loss function')
    parser.add_argument('--lradj', type=str, default='type3', help='adjust learning rate')
    parser.add_argument('--pct_start', type=float, default=0.3, help='pct_start')
    parser.add_argument('--use_amp', action='store_true', help='use automatic mixed precision training', default=False)
    parser.add_argument('--eval_interval', type=int, default=10, help='evaluation interval')

    # ---- EMA / SpecLoss / TTA ----
    parser.add_argument('--use_ema', action='store_true', default=False)
    parser.add_argument('--ema_decay', type=float, default=0.999)

    # GPU
    parser.add_argument('--use_gpu', type=bool, default=True, help='use gpu')
    parser.add_argument('--gpu', type=int, default=0, help='gpu')
    parser.add_argument('--use_multi_gpu', action='store_true', help='use multiple gpus', default=False)
    parser.add_argument('--devices', type=str, default='cuda:0', help='device ids of multile gpus')
    parser.add_argument('--test_flop', action='store_true', default=False, help='See process/tools for usage')

    # ablation
    parser.add_argument('--use_multiscale', type=str2bool, default=True)
    parser.add_argument('--use_patch', type=str2bool, default=True)
    parser.add_argument('--use_freq', type=str2bool, default=True)
    parser.add_argument('--use_topo', type=str2bool, default=True)

    args = parser.parse_args()
    main(args)