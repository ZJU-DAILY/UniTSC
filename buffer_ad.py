import os
import argparse
import time
import warnings

import torch
import torch.nn as nn

from models.backbone import Model
from tools.utils import set_seed
from data_provider.data_factory import data_provider
from tools.exp import model_test_anomaly, model_train_anomaly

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

    save_dir = os.path.join(args.buffer_path, f"{args.data_name}_{args.seq_len}")
    save_dir = os.path.join(save_dir, args.model)
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)
    print("Replay buffer will be saved to:", save_dir)

    train_data, train_loader = data_provider(args, flag="train")
    test_data, test_loader = data_provider(args, flag="test")

    criterion = nn.MSELoss().to(args.device)
    print("Task: Anomaly Detection (Reconstruction) -> Using MSELoss")

    train_epochs = args.train_epochs
    trajectories = []  # List[ List[state_dict] ]

    best_precision, best_recall, best_f1 = float("-inf"), float("-inf"), float("-inf")

    for it in range(args.num_experts):
        print(f"\n================== Expert {it + 1} / {args.num_experts} ==================")
        set_seed(args.seed + it)

        teacher_net = Model(args).to(args.device)
        teacher_net.train()

        teacher_optim = torch.optim.SGD(teacher_net.parameters(), lr=args.lr_teacher, momentum=args.mom, weight_decay=args.l2)

        teacher_net.return_symbol = True

        timestamps = []
        timestamps.append([p.detach().cpu() for p in teacher_net.parameters()])

        start_time = time.time()
        for e in range(train_epochs):
            avg_epoch_loss = model_train_anomaly(
                args, teacher_net, teacher_optim, criterion, train_loader, e, use_symbol_loss=True, lambda_symbol=0.1
            )
            print(
                f"[Expert {it + 1}] Epoch {e + 1}/{train_epochs} | "
                f"train_loss={avg_epoch_loss:.6f}"
            )

            if (e + 1) % args.eval_interval == 0:
                prev_flag = getattr(teacher_net, 'return_symbol', False)
                teacher_net.return_symbol = False

                loss, precision, recall, f_score = model_test_anomaly(
                    args, teacher_net, teacher_optim, criterion, train_loader, test_loader
                )
                print(
                    f"[Expert {it + 1}] Eval @ epoch {e + 1}: "
                    f"train_loss={loss:4f}, Precision={precision:.4f}, "
                    f"Recall={recall:.4f}, F_score={f_score:.4f}"
                )
                best_precision = max(best_precision, precision)
                best_recall = max(best_recall, recall)
                best_f1 = max(best_f1, f_score)

                teacher_net.return_symbol = prev_flag

            timestamps.append([p.detach().cpu() for p in teacher_net.parameters()])

        end_time = time.time()
        print(
            f"[Expert {it + 1}] Training finished in {end_time - start_time:.2f} seconds. "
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
    print(f"Best Precision: {best_precision:.4f}, Best Recall: {best_recall:.4f}, Best F1 Score: {best_f1:.4f}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Buffer for Anomaly Detection")

    parser.add_argument("--num_experts", type=int, default=10, help="number of teacher networks")
    parser.add_argument("--lr_teacher", type=float, default=1e-3, help="learning rate for teacher")
    parser.add_argument("--buffer_path", type=str, default="./buffers", help="buffer path")
    parser.add_argument('--mom', type=float, default=0.9, help='momentum')
    parser.add_argument('--l2', type=float, default=0, help='l2 regularization')
    parser.add_argument('--save_interval', type=int, default=2)
    parser.add_argument("--seed", type=int, default=42, help="random seed")
    parser.add_argument("--eval_interval", type=int, default=1, help="evaluate interval (in epochs)")

    # basic config
    parser.add_argument("--is_training", type=int, default=1, help="status")
    parser.add_argument("--model_id", type=str, default="ad", help="model id")
    parser.add_argument("--model", type=str, default="TSTPatch", help="backbone model name")
    parser.add_argument("--task_name", type=str, default="anomaly_detection", help="task name")

    # data loader
    parser.add_argument("--data", type=str, default="custom", help="dataset type")
    parser.add_argument("--data_name", type=str, default="exchange")
    parser.add_argument("--root_path", type=str, default="./datasets/", help="root path of the data file")
    parser.add_argument("--data_path", type=str, default="exchange_rate/exchange_rate.csv", help="data file")
    parser.add_argument(
        "--features",
        type=str,
        default="M",
        help="M:multivariate predict multivariate, S:univariate predict univariate, MS:multivariate predict univariate",
    )
    parser.add_argument("--target", type=str, default="OT", help="target feature in S or MS task")
    parser.add_argument(
        "--freq",
        type=str,
        default="d",
        help="freq for time features encoding, e.g. s,t,h,d,b,w,m",
    )
    parser.add_argument("--checkpoints", type=str, default="./checkpoints/", help="location of model checkpoints")

    # sequence lengths
    parser.add_argument("--seq_len", type=int, default=96, help="input sequence length")
    parser.add_argument("--label_len", type=int, default=48, help="(unused) kept for compatibility")
    parser.add_argument("--pred_len", type=int, default=96, help="(unused in AD) kept for compatibility")

    # anomaly detection
    parser.add_argument("--anomaly_ratio", type=float, default=1, help="proportion of anomalies in the dataset")

    # PatchTST / Transformer config
    parser.add_argument("--fc_dropout", type=float, default=0.05, help="fully connected dropout")
    parser.add_argument("--head_dropout", type=float, default=0.0, help="head dropout")
    parser.add_argument("--patch_len", type=int, default=16, help="patch length")
    parser.add_argument("--stride", type=int, default=8, help="stride")
    parser.add_argument("--padding_patch", default="end", help="None: None; end: padding on the end")
    parser.add_argument("--revin", type=int, default=1, help="RevIN; True 1 False 0")
    parser.add_argument("--affine", type=int, default=0, help="RevIN-affine; True 1 False 0")
    parser.add_argument("--subtract_last", type=int, default=0, help="0: mean; 1: last")
    parser.add_argument("--decomposition", type=int, default=1, help="use decomposition or not")
    parser.add_argument("--decomp_type", type=str, default="both", help="none, trend, season")
    parser.add_argument("--use_freq", type=bool, default=True, help="use frequency domain embedding")
    parser.add_argument("--kernel_size", type=int, default=25, help="decomposition kernel size")
    parser.add_argument("--individual", type=int, default=1, help="individual head or shared head")

    parser.add_argument("--embed_type", type=int, default=0, help="embedding type")
    parser.add_argument("--enc_in", type=int, default=8, help="encoder input size")
    parser.add_argument("--dec_in", type=int, default=8, help="decoder input size")
    parser.add_argument("--c_out", type=int, default=8, help="output size")
    parser.add_argument("--d_model", type=int, default=128, help="model dimension")
    parser.add_argument("--n_heads", type=int, default=16, help="number of attention heads")
    parser.add_argument("--e_layers", type=int, default=3, help="number of encoder layers")
    parser.add_argument("--d_layers", type=int, default=1, help="number of decoder layers")
    parser.add_argument("--d_ff", type=int, default=256, help="feed-forward dimension")
    parser.add_argument("--moving_avg", type=int, default=25, help="moving average window")
    parser.add_argument("--factor", type=int, default=1, help="attention factor")
    parser.add_argument("--dropout", type=float, default=0.05, help="dropout")
    parser.add_argument("--embed", type=str, default="timeF", help="time feature encoding")
    parser.add_argument("--activation", type=str, default="gelu", help="activation")
    parser.add_argument("--output_attention", action="store_true", help="whether to output attention")
    parser.add_argument("--do_predict", action="store_true", help="whether to predict future data")

    # optimization
    parser.add_argument("--num_workers", type=int, default=2, help="data loader num workers")
    parser.add_argument("--itr", type=int, default=1, help="experiments times (unused here)")
    parser.add_argument("--train_epochs", type=int, default=50, help="train epochs")
    parser.add_argument("--batch_size", type=int, default=256, help="batch size")
    parser.add_argument("--patience", type=int, default=10, help="early stopping patience (unused here)")
    parser.add_argument("--learning_rate", type=float, default=1e-4, help="(unused, kept for compatibility)")
    parser.add_argument("--des", type=str, default="ad", help="exp description")
    parser.add_argument("--loss", type=str, default="mse", help="loss function name")
    parser.add_argument("--lradj", type=str, default="type3", help="lr adjust type")
    parser.add_argument("--pct_start", type=float, default=0.3, help="pct_start for OneCycle (unused here)")
    parser.add_argument("--use_amp", action="store_true", default=False, help="use AMP or not")

    # GPU
    parser.add_argument("--use_gpu", type=bool, default=True, help="use gpu")
    parser.add_argument("--use_multi_gpu", action="store_true", default=False, help="use multiple gpus")
    parser.add_argument("--devices", type=str, default="cuda:0", help="device ids of multiple gpus")
    parser.add_argument("--test_flop", action="store_true", default=False, help="for FLOPs test")

    args = parser.parse_args()
    main(args)
