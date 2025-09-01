import argparse
import logging
import os
import random
import sys
import time
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from tensorboardX import SummaryWriter
from torch.nn.modules.loss import BCEWithLogitsLoss, MSELoss, CrossEntropyLoss
from torch.utils.data import DataLoader
from tqdm import tqdm
from torchvision import transforms
from sklearn.metrics import confusion_matrix, roc_auc_score
import torch.nn.functional as F

def trainer_prostate(args, model, snapshot_path):
    from data_utils.dataset_own import Prostate_dataset, RandomGenerator, data_reader
    logging.basicConfig(filename=snapshot_path + "/log.txt", level=logging.INFO,
                        format='[%(asctime)s.%(msecs)03d] %(message)s', datefmt='%H:%M:%S')
    logging.getLogger().addHandler(logging.StreamHandler(sys.stdout))
    logging.info(str(args))
    json_path = args.json_path
    fold = args.fold
    base_lr = args.base_lr
    batch_size = args.batch_size * args.n_gpu
    train_ls, val_ls, test_ls = data_reader(json_path=json_path, fold=fold)
    db_train = Prostate_dataset(base_dir=args.root_path, sample_ls=train_ls, roi_type=args.roi_type,
                               transform=transforms.Compose(
                                   [RandomGenerator(split="train")]))
    db_val = Prostate_dataset(base_dir=args.root_path, sample_ls = val_ls, roi_type=args.roi_type,
                               transform=transforms.Compose(
                                   [RandomGenerator(split="validation")]))
    
    db_test = Prostate_dataset(base_dir=args.root_path, sample_ls=test_ls, roi_type=args.roi_type,
                            transform=transforms.Compose(
                                [RandomGenerator(split="test")]))
    print("The length of train set is: {}".format(len(db_train)))
    print("The length of validation set is: {}".format(len(db_val)))
    print("The length of test set is: {}".format(len(db_test)))

    def worker_init_fn(worker_id):
        random.seed(args.seed + worker_id)
    trainloader = DataLoader(db_train, batch_size=batch_size, shuffle=True, num_workers=8, pin_memory=True,
                             worker_init_fn=worker_init_fn, drop_last=True)
    valloader = DataLoader(db_test, batch_size=1, shuffle=False, num_workers=4, pin_memory=True, worker_init_fn=worker_init_fn)
    # testloader = DataLoader(db_val, batch_size=1, shuffle=False, num_workers=4, pin_memory=True, worker_init_fn=worker_init_fn)
    if args.n_gpu > 1:
        model = nn.DataParallel(model)
    max_epoch = args.max_epochs
    max_iterations = args.max_epochs * len(trainloader)
    model.train()
    bce_loss = BCEWithLogitsLoss(pos_weight=torch.tensor([2.0])).cuda()
    optimizer = optim.SGD(model.parameters(), lr=base_lr, momentum=0.9, weight_decay=0.01)
    schedular = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer = optimizer, T_max= max_iterations)
    writer = SummaryWriter(snapshot_path + '/log')
    iter_num = 0
    logging.info("{} iterations per epoch. {} max iterations ".format(len(trainloader), max_iterations))
    best_performance = 0.0
    iterator = tqdm(range(max_epoch), ncols=70)
    for epoch_num in iterator:
        loss_ls = []
        for i_batch, sampled_batch in enumerate(trainloader):
            dwi_img_batch, t2_img_batch, cli_data_batch, label_batch = sampled_batch["dwi_img"], sampled_batch["t2_img"], sampled_batch["cli_data"], sampled_batch["label"] 
            dwi_img_batch, t2_img_batch, cli_data_batch, label_batch = dwi_img_batch.cuda(), t2_img_batch.cuda(), cli_data_batch.cuda(), label_batch.cuda()
            outputs = model(dwi_img_batch, t2_img_batch, cli_data_batch)
            loss = bce_loss(outputs.squeeze(1), label_batch)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            schedular.step()
            loss_ls.append(loss.item())
            iter_num = iter_num + 1
            writer.add_scalar('info/total_loss', loss, iter_num)

            logging.info('iteration %d : loss : %f' % (iter_num, loss.item()))
        logging.info('epoch %d : loss : %f' % (epoch_num, np.mean(loss_ls)))
        if epoch_num % args.val_every == 0:
            model.eval()
            val_acc, val_sens, val_spec, val_auc, val_score_array, val_label_array = val_epoch(model, epoch_num, args, valloader)
            train_acc, train_sens, train_spec, train_auc, train_score_array, train_label_array = val_epoch(model, epoch_num, args, trainloader)
            model.train()
            epoch_time = time.time()
            print(
                "Final validation stats {}/{}".format(epoch_num, args.max_epochs - 1),
                ", Accuracy:",
                val_acc,
                ", AUC:",
                val_auc,
                ", Specifity:",
                val_spec,
                ", Sensitivity",
                val_sens,
                ", time {:.2f}s".format(time.time() - epoch_time),

            )
            writer.add_scalar("Mean_Val_Accuracy", val_acc, epoch_num)
            writer.add_scalar("Mean_Val_Specificity", val_spec, epoch_num)
            writer.add_scalar("Mean_Val_Sensitivity", val_sens, epoch_num)
            writer.add_scalar("Mean_Val_AUC", val_auc, epoch_num)
            logging.info('epoch %d : Val_Acc : %2f Val_Auc : %2f Val_Spec : %2f Val_Sens : %2f' % (epoch_num, val_acc, val_auc,
                                            val_spec, val_sens))
            logging.info('epoch %d : Train_Acc : %2f Train_Auc : %2f Train_Spec : %2f Train_Sens : %2f' % (epoch_num, train_acc, train_auc,
                                train_spec, train_sens))
            performance = (val_acc + val_auc + val_spec + val_sens) / 4
            if performance > best_performance:
                best_performance = performance
                logging.info("Best performance {}".format(best_performance))

                if epoch_num > 15:
                    val_result_save_path = os.path.join(snapshot_path, "val_{}_acc_{}_auc_{}.npz".format(epoch_num, val_acc, val_auc))
                    np.savez(val_result_save_path, scores = val_score_array, labels = val_label_array)
                    train_result_save_path = os.path.join(snapshot_path, "train_{}_acc_{}_auc_{}.npz".format(epoch_num, train_acc, train_auc))
                    np.savez(train_result_save_path, scores = train_score_array, labels = train_label_array)
                    
                    save_mode_path = os.path.join(snapshot_path, 'model' + '.pth')
                    logging.info("save best model to {}".format(save_mode_path))
                    torch.save(model.state_dict(), save_mode_path)


        if epoch_num >= max_epoch - 1:
            save_mode_path = os.path.join(snapshot_path, 'model_final' + '.pth')
            torch.save(model.state_dict(), save_mode_path)
            logging.info("save model to {}".format(save_mode_path))
            iterator.close()
            break

    writer.close()
    return "Training Finished!"

def val_epoch(model, epoch_num, args, data_loader):
    score_ls = []
    pred_ls = []
    label_ls = []
    with torch.no_grad():
        for i_batch, sampled_batch in enumerate(data_loader):
            dwi_img_batch, t2_img_batch, cli_data_batch, label_batch = sampled_batch["dwi_img"], sampled_batch["t2_img"], sampled_batch["cli_data"], sampled_batch["label"] 
            dwi_img_batch, t2_img_batch, cli_data_batch, label_batch = dwi_img_batch.cuda(), t2_img_batch.cuda(), cli_data_batch.cuda(), label_batch.cuda()
            outputs = model(dwi_img_batch, t2_img_batch, cli_data_batch)
            pred_score = F.sigmoid(outputs)
            pred = pred_score > 0.5
            label_batch = label_batch.cpu().numpy()
            pred_score = pred_score.cpu().numpy()
            pred = pred.cpu().numpy()
            for i in range(pred_score.shape[0]):
                score_ls.append(pred_score[i])
                pred_ls.append(pred[i])
                label_ls.append(label_batch[i])
    val_auc = roc_auc_score(label_ls, score_ls)
    tn, fp, fn, tp = confusion_matrix(label_ls, pred_ls).ravel()
    val_spec = tn / (tn + fp)
    val_acc = (tp + tn) / (tp + tn + fp + fn)
    val_sens = tp / (tp + fn)

    return val_acc, val_sens, val_spec, val_auc, np.array(score_ls), np.array(label_ls)


