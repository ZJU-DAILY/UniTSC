import os

import torch
import numpy as np
from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support
from torch.utils.data import Dataset

from .metrics import metric, cal_accuracy, cal_f1, adjustment
from .utils import adjust_learning_rate, EarlyStopping, build_imputation_mask
from torch.optim import lr_scheduler
import torch.nn as nn
import time


def get_time():
    return str(time.strftime("[%Y-%m-%d %H:%M:%S]", time.localtime()))

def symbol_relation_loss(symbol_logits, lambda_sym=0.1, eps=1e-8):
    if lambda_sym <= 0:
        return torch.tensor(0.0, device=symbol_logits.device)

    p = torch.softmax(symbol_logits, dim=-1)  # [B, K]
    # per-sample entropy H(p_i)
    ent_per = -(p * (p + eps).log()).sum(dim=-1).mean()
    # marginal entropy H(\bar{p})
    p_mean = p.mean(dim=0)  # [K]
    ent_marg = -(p_mean * (p_mean + eps).log()).sum()
    loss = ent_per - ent_marg
    return lambda_sym * loss


def model_train_forecast(args, model, model_optim, criterion, train_loader, epochs, use_symbol_loss=False, lambda_symbol=None):
    model.train()
    train_loss = []

    train_steps = len(train_loader)
    # scheduler = lr_scheduler.OneCycleLR(optimizer=model_optim,
    #                                     steps_per_epoch=train_steps,
    #                                     pct_start=args.pct_start,
    #                                     epochs=args.train_epochs,
    #                                     max_lr=args.learning_rate)

    for i, (batch_x, batch_y, batch_x_mark, batch_y_mark) in enumerate(train_loader):
        model_optim.zero_grad()

        batch_x = batch_x.float().to(args.device)
        batch_y = batch_y.float().to(args.device)
        batch_x_mark = batch_x_mark.float().to(args.device)

        out = model(batch_x, batch_x_mark)

        symbol_logits = None
        if isinstance(out, tuple):
            outputs, symbol_logits = out
        else:
            outputs = out

        f_dim = -1 if args.features == 'MS' else 0
        outputs = outputs[:, -args.pred_len:, f_dim:]
        batch_y = batch_y[:, -args.pred_len:, f_dim:].to(args.device)

        loss_pred = criterion(outputs, batch_y)
        loss = loss_pred

        if use_symbol_loss and (symbol_logits is not None):
            lam = lambda_symbol
            if lam is None:
                lam = getattr(args, "lambda_symbol_teacher", 0.1)
            if lam != 0:
                loss_sym = symbol_relation_loss(symbol_logits, lambda_sym=lam)
                loss = loss + loss_sym
        train_loss.append(loss_pred.item())

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        model_optim.step()

    train_loss = np.average(train_loss)
    return train_loss


def model_test_forecast(args, model, model_optim, criterion, data_loader):
    preds, trues, total_loss = [], [], []

    model.eval()
    with torch.no_grad():
        for i, (batch_x, batch_y, batch_x_mark, batch_y_mark) in enumerate(data_loader):
            batch_x = batch_x.float().to(args.device, non_blocking=True)
            batch_y = batch_y.float().to(args.device, non_blocking=True)
            batch_x_mark = batch_x_mark.float().to(args.device, non_blocking=True)

            outputs = model(batch_x, batch_x_mark)
            f_dim = -1 if args.features == 'MS' else 0
            outputs = outputs[:, -args.pred_len:, f_dim:]

            f_dim = -1 if args.features == 'MS' else 0
            target = batch_y[:, -args.pred_len:, f_dim:]

            loss = criterion(outputs, target)
            total_loss.append(loss.item())
            preds.append(outputs.detach().cpu().numpy())
            trues.append(target.detach().cpu().numpy())

    preds = np.concatenate(preds, axis=0)
    trues = np.concatenate(trues, axis=0)
    total_loss = float(np.mean(total_loss))
    mae, mse, rmse, mape, mspe, rse = metric(preds, trues)
    return total_loss, mae, mse, rmse


def model_train_cls(args, model, model_optim, criterion, train_loader, epochs,
                    use_symbol_loss=False, lambda_symbol=None):
    model.train()
    train_loss = []

    for i, (batch_x, label, padding_mask) in enumerate(train_loader):
        model_optim.zero_grad()

        batch_x = batch_x.float().to(args.device)
        label = label.long().to(args.device).squeeze(-1)
        padding_mask = padding_mask.float().to(args.device)

        out = model(batch_x, padding_mask)

        symbol_logits = None
        if isinstance(out, tuple):
            outputs, symbol_logits = out
        else:
            outputs = out

        loss_ce = criterion(outputs, label)
        loss = loss_ce

        if use_symbol_loss and (symbol_logits is not None):
            lam = lambda_symbol
            if lam is None:
                lam = getattr(args, "lambda_symbol_teacher", 0.1)
            if lam != 0:
                loss_sym = symbol_relation_loss(symbol_logits, lambda_sym=lam)
                loss = loss + loss_sym
        train_loss.append(loss_ce.item())

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=4.0)
        model_optim.step()

    train_loss = np.average(train_loss)
    return train_loss


def model_test_cls(args, model, model_optim, criterion, data_loader):
    preds_list, trues_list, total_loss = [], [], []

    model.eval()
    with torch.no_grad():
        for i, (batch_x, label, padding_mask) in enumerate(data_loader):
            batch_x = batch_x.float().to(args.device)
            label = label.long().to(args.device).squeeze()
            padding_mask = padding_mask.float().to(args.device)

            outputs = model(batch_x, padding_mask)

            loss = criterion(outputs, label)
            total_loss.append(loss.item())

            preds_list.append(outputs.detach())
            trues_list.append(label)

    total_loss = float(np.mean(total_loss))
    preds = torch.cat(preds_list, 0)
    trues = torch.cat(trues_list, 0)

    probs = torch.nn.functional.softmax(preds)  # (total_samples, num_classes)
    predictions = torch.argmax(probs, dim=1).cpu().numpy()
    trues = trues.flatten().cpu().numpy()
    acc = cal_accuracy(predictions, trues)
    f1 = cal_f1(predictions, trues)

    return total_loss, acc, f1, 0.0

def model_train_imputation(args, model, model_optim, criterion, train_loader, epochs, mask_rate=0.2,
                           use_symbol_loss=False, lambda_symbol=None):
    model.train()
    train_loss = []

    for i, batch in enumerate(train_loader):
        batch_x, batch_y, batch_x_mark, batch_y_mark = batch
        B, T, N = batch_x.shape
        mask = torch.rand((B, T, N), device=args.device)
        mask[mask <= args.mask_rate] = 0  # masked
        mask[mask > args.mask_rate] = 1

        model_optim.zero_grad()
        batch_x = batch_x.float().to(args.device)
        mask = mask.to(args.device)
        x_in = batch_x.masked_fill(mask == 0, 0.0)

        out = model(x_in, mask)
        symbol_logits = None
        if isinstance(out, tuple):
            outputs, symbol_logits = out
        else:
            outputs = out

        f_dim = -1 if args.features == 'MS' else 0
        outputs = outputs[:, :, f_dim:]
        batch_x = batch_x[:, :, f_dim:]
        mask = mask[:, :, f_dim:]

        loss_pred = criterion(outputs[mask == 0], batch_x[mask == 0])

        loss = loss_pred

        if use_symbol_loss and (symbol_logits is not None):
            lam = lambda_symbol
            if lam is None:
                lam = getattr(args, "lambda_symbol_teacher", 0.1)
            if lam != 0:
                loss_sym = symbol_relation_loss(symbol_logits, lambda_sym=lam)
                loss = loss + loss_sym

        train_loss.append(loss_pred.item())

        loss.backward()
        # torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        model_optim.step()

    return float(np.average(train_loss))


def model_test_imputation(args, model, model_optim, criterion, data_loader, mask_rate=0.2):
    total_loss = []
    preds = []
    trues = []
    masks = []

    model.eval()
    with torch.no_grad():
        for i, (batch_x, batch_y, batch_x_mark, batch_y_mark) in enumerate(data_loader):
            batch_x = batch_x.float().to(args.device)
            batch_x_mark = batch_x_mark.float().to(args.device)

            B, T, N = batch_x.shape
            mask = torch.rand((B, T, N), device=args.device)
            mask[mask <= args.mask_rate] = 0  # masked
            mask[mask > args.mask_rate] = 1

            x_in = batch_x.masked_fill(mask == 0, 0.0)

            outputs = model(x_in, mask)

            f_dim = -1 if args.features == 'MS' else 0
            outputs = outputs[:, :, f_dim:]
            batch_x = batch_x[:, :, f_dim:]
            mask = mask[:, :, f_dim:]

            loss = criterion(outputs[mask == 0], batch_x[mask == 0])
            total_loss.append(loss.item())

            preds.append(outputs.detach().cpu().numpy())
            trues.append(batch_x.detach().cpu().numpy())
            masks.append(mask.detach().cpu())

    if len(preds) == 0:
        return 0.0, 0.0, 0.0, 0.0

    preds = np.concatenate(preds, 0)
    trues = np.concatenate(trues, 0)
    masks = np.concatenate(masks, 0)

    mae, mse, rmse, mape, mspe, rse = metric(preds[masks == 0], trues[masks == 0])

    return float(np.mean(total_loss)), mae, mse, rmse



def model_train_anomaly(args, model, model_optim, criterion, train_loader, epochs,
                        use_symbol_loss=False, lambda_symbol=None):
    model.train()
    train_loss = []

    for i, batch in enumerate(train_loader):
        if isinstance(batch, (tuple, list)):
            batch_x = batch[0]
        else:
            batch_x = batch
        model_optim.zero_grad()
        batch_x = batch_x.float().to(args.device)
        out = model(batch_x)

        symbol_logits = None
        if isinstance(out, tuple):
            outputs, symbol_logits = out
        else:
            outputs = out

        f_dim = -1 if args.features == 'MS' else 0
        outputs = outputs[:, :, f_dim:]  # [B, L, D]
        target = batch_x[:, :, f_dim:]  # [B, L, D]

        loss_rec = criterion(outputs, target)
        loss = loss_rec

        if use_symbol_loss and (symbol_logits is not None):
            lam = lambda_symbol
            if lam is None:
                lam = getattr(args, "lambda_symbol_teacher", 0.1)
            if lam != 0:
                loss_sym = symbol_relation_loss(symbol_logits, lambda_sym=lam)
                loss = loss + loss_sym
        # ================================

        train_loss.append(loss_rec.item())

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        model_optim.step()

    return float(np.average(train_loss))


def model_test_anomaly(args, model, model_optim, criterion, train_loader, test_loader):
    train_energy_list = []

    model.eval()
    with torch.no_grad():
        for batch in train_loader:
            batch_x = batch[0]
            batch_x = batch_x.float().to(args.device, non_blocking=True)

            outputs = model(batch_x)  # [B, L, C]

            f_dim = -1 if args.features == 'MS' else 0
            outputs = outputs[:, :, f_dim:]           # [B, L, D]
            target = batch_x[:, :, f_dim:]

            score = torch.mean((target - outputs) ** 2, dim=-1)  # [B, L]
            train_energy_list.append(score.detach().cpu().numpy())

    if len(train_energy_list) > 0:
        train_energy = np.concatenate(train_energy_list, axis=0).reshape(-1)
    else:
        train_energy = np.zeros(0, dtype=np.float32)

    test_energy_list = []
    test_labels_list = []

    model.eval()
    with torch.no_grad():
        for batch in test_loader:
            batch_x = batch[0]
            batch_y = batch[1]

            batch_x = batch_x.float().to(args.device, non_blocking=True)

            outputs = model(batch_x)  # [B, L, C]
            f_dim = -1 if args.features == 'MS' else 0
            outputs = outputs[:, :, f_dim:]           # [B, L, D]
            target = batch_x[:, :, f_dim:]
            loss = criterion(outputs, target)

            score = torch.mean((target - outputs) ** 2, dim=-1)  # [B, L]
            test_energy_list.append(score.detach().cpu().numpy())
            test_labels_list.append(batch_y)

    if len(test_energy_list) > 0:
        test_energy = np.concatenate(test_energy_list, axis=0).reshape(-1)
    else:
        test_energy = np.zeros(0, dtype=np.float32)

    labels = np.concatenate(test_labels_list, axis=0).reshape(-1)
    labels = np.asarray(labels).astype(int)

    if train_energy.size > 0:
        combined_energy = np.concatenate([train_energy, test_energy], axis=0)
    else:
        combined_energy = test_energy

    threshold = np.percentile(combined_energy, 100 - args.anomaly_ratio)
    # print("Threshold :", threshold)

    pred = (test_energy > threshold).astype(int)
    gt = labels

    gt, pred = adjustment(gt, pred)

    pred = np.asarray(pred).astype(int)
    gt = np.asarray(gt).astype(int)

    accuracy = accuracy_score(gt, pred)
    precision, recall, f_score, _ = precision_recall_fscore_support(
        gt, pred, average='binary', zero_division=0
    )

    return loss, precision, recall, f_score


def model_evaluate(args, model, model_optim, criterion, train_loader, epoch, Epoch):
    train_loss = []
    train_steps = len(train_loader)
    # scheduler = lr_scheduler.OneCycleLR(optimizer=model_optim,
    #                                     steps_per_epoch=train_steps,
    #                                     pct_start=args.pct_start,
    #                                     epochs=args.train_epochs,
    #                                     max_lr=args.lr_teacher)
    # scheduler = torch.optim.lr_scheduler.MultiStepLR(
    #     model_optim,
    #     milestones=[Epoch // 2],
    #     gamma=0.1
    # )

    model.train()
    mask_rate = getattr(args, "mask_rate", 0.2)

    for i, batch in enumerate(train_loader):
        batch_x = batch[0]
        batch_y = batch[1]
        model_optim.zero_grad()
        batch_x = batch_x.float().to(args.device)

        if args.task_name == 'classification':
            batch_y = batch_y.long().to(args.device).squeeze()
        else:
            batch_y = batch_y.float().to(args.device)

        if args.task_name == 'classification':
            outputs = model(batch_x)
            loss = criterion(outputs, batch_y)

        elif args.task_name == 'imputation':
            B, T, N = batch_x.shape
            rate = mask_rate if mask_rate is not None else getattr(args, "mask_rate", 0.2)
            mask = torch.rand((B, T, N), device=args.device)
            mask = (mask > rate).float()  # 1: keep, 0: masked
            inp = batch_x.masked_fill(mask == 0, 0.0)

            outputs = model(inp, mask)

            f_dim = -1 if args.features == 'MS' else 0
            outputs = outputs[:, :, f_dim:]
            batch_x = batch_x[:, :, f_dim:]
            mask = mask[:, :, f_dim:]

            impute_mask = (1.0 - mask).to(args.device)
            if impute_mask.sum() > 0:
                loss = ((outputs - batch_x) ** 2 * impute_mask).sum() / impute_mask.sum()
            else:
                loss = criterion(outputs, batch_x)

        elif args.task_name == 'anomaly_detection':
            outputs = model(batch_x)

            f_dim = -1 if args.features == 'MS' else 0
            outputs = outputs[:, :, f_dim:]
            target = batch_x[:, :, f_dim:]
            loss = criterion(outputs, target)

        else:
            outputs = model(batch_x)

            f_dim = -1 if args.features == 'MS' else 0
            outputs = outputs[:, -args.pred_len:, f_dim:]
            target = batch_y[:, -args.pred_len:, f_dim:].to(args.device)
            loss = criterion(outputs, target)

        train_loss.append(loss.item())

        loss.backward()
        model_optim.step()

        # adjust_learning_rate(model_optim, scheduler, epoch + 1, args, printout=False)
        # scheduler.step()

    train_loss = np.average(train_loss)
    return train_loss


def evaluate_synset(net, x_sys, y_sys, test_loader, args, mask_rate=None, train_loader=None):
    lr = float(args.lr_train_syn)
    Epoch = int(args.epoch_eval_train)
    lr_schedule = [Epoch // 2 + 1]
    optimizer = torch.optim.SGD(net.parameters(), lr=float(args.lr_train_syn), momentum=0.9)

    train_loader = torch.utils.data.TensorDataset(x_sys, y_sys)
    train_loader = torch.utils.data.DataLoader(train_loader, batch_size=args.batch_size, shuffle=True, num_workers=0)

    if args.task_name == 'classification':
        criterion = nn.CrossEntropyLoss().to(args.device)
    else:
        criterion = nn.MSELoss().to(args.device)

    loss_train_list = []

    early_stopping = EarlyStopping(patience=args.patience, verbose=True)
    start = time.time()
    path = os.path.join(args.checkpoints, args.save_path)
    if not os.path.exists(path):
        os.makedirs(path)

    for ep in range(Epoch + 1):
        loss_train = model_evaluate(args, net, optimizer, criterion, train_loader, ep, Epoch)
        loss_train_list.append(loss_train)
        if ep in lr_schedule:
            lr *= 0.1
            optimizer = torch.optim.SGD(net.parameters(), lr=lr, momentum=0.5)

        if args.task_name == 'classification':
            vail_loss, acc, f1, _ = model_test_cls(args, net, optimizer, criterion, test_loader)
        elif args.task_name == 'imputation':
            vail_loss, mae, mse, rmse = model_test_imputation(
                args, net, optimizer, criterion, test_loader,
                mask_rate=mask_rate
            )
        elif args.task_name == 'anomaly_detection':
            vail_loss, precision, recall, f_score = model_test_anomaly(
                args, net, optimizer, criterion, train_loader, test_loader
            )
        else:
            vail_loss, mae, mse, rmse = model_test_forecast(args, net, optimizer, criterion, test_loader)

        early_stopping(vail_loss, net, path)
        if early_stopping.early_stop:
            break

    best_model_path = path + '/' + 'checkpoint.pth'
    net.load_state_dict(torch.load(best_model_path))

    time_train = time.time() - start

    with torch.no_grad():
        if args.task_name == 'classification':
            loss, acc, f1, _ = model_test_cls(args, net, optimizer, criterion, test_loader)
            print('%s Evaluate: epoch = %04d train time = %.4f s train loss = %.6f , test acc = %.4f, '
                  'test f1 = %.4f' % (get_time(), Epoch, time_train, loss_train, acc, f1))
            return net, 0, acc, f1

        elif args.task_name == 'imputation':
            loss, mae, mse, rmse = model_test_imputation(
                args, net, optimizer, criterion, test_loader,
                mask_rate=getattr(args, "mask_rate", 0.2)
            )
            print('%s Evaluate (Imputation): epoch = %04d train time = %.4f s train loss = %.6f , '
                  'test mae = %.4f, test mse = %.4f' %
                  (get_time(), Epoch, time_train, loss_train, mae, mse))
            return net, 0, mae, mse

        elif args.task_name == 'anomaly_detection':
            loss, precision, recall, f_score = model_test_anomaly(
                args, net, optimizer, criterion, train_loader, test_loader
            )
            print('%s Evaluate (Anomaly): epoch = %04d train time = %.4f s train loss = %.6f , '
                  'test precision = %.6f, test recall = %.6f, test f_score = %.6f' %
                  (get_time(), Epoch, time_train, loss_train, precision, recall, f_score))
            return net, precision, recall, f_score

        elif args.task_name == 'long_term_forecast' or args.task_name == 'short_term_forecast':
            loss, mae, mse, rmse = model_test_forecast(args, net, optimizer, criterion, test_loader)
            print('%s Evaluate: epoch = %04d train time = %.4f s train loss = %.6f , test mae = %.4f, '
                  'test mse = %.4f' % (get_time(), Epoch, time_train, loss_train, mae, mse))
            return net, 0, mae, mse
