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
from torch.nn.modules.loss import BCEWithLogitsLoss
from torch.utils.data import DataLoader
from tqdm import tqdm
from torchvision import transforms
import monai
from monai.losses.dice import DiceLoss
from monai.metrics import DiceMetric
from monai.utils.enums import MetricReduction
from monai.data import decollate_batch

def trainer_prostate(args, model, snapshot_path):
    from data_utils.dataset_seg import ProstateSegDataset, RandomGenerator, data_reader
    logging.basicConfig(filename=snapshot_path + "/log.txt", level=logging.INFO,
                        format='[%(asctime)s.%(msecs)03d] %(message)s', datefmt='%H:%M:%S')
    logging.getLogger().addHandler(logging.StreamHandler(sys.stdout))
    logging.info(str(args))
    json_path = args.json_path
    fold = args.fold
    base_lr = args.base_lr
    batch_size = args.batch_size * args.n_gpu
    train_ls, val_ls = data_reader(json_path=json_path, fold=fold)
    db_train = ProstateSegDataset(base_dir=args.root_path, sample_ls=train_ls, roi_type=args.roi_type, 
                                  img_modal=args.image_modal,
                               transform=transforms.Compose(
                                   [RandomGenerator(split="train")]))
    db_val = ProstateSegDataset(base_dir=args.root_path, sample_ls = val_ls, roi_type=args.roi_type,
                                img_modal=args.image_modal,
                               transform=transforms.Compose(
                                   [RandomGenerator(split="validation")]))
    print("The length of train set is: {}".format(len(db_train)))
    print("The length of validation set is: {}".format(len(db_val)))

    def worker_init_fn(worker_id):
        random.seed(args.seed + worker_id)

    trainloader = DataLoader(db_train, batch_size=batch_size, shuffle=True, num_workers=8, pin_memory=True,
                             worker_init_fn=worker_init_fn, drop_last=True)
    valloader = DataLoader(db_val, batch_size=1, shuffle=False, num_workers=4, pin_memory=True, worker_init_fn=worker_init_fn)
    # testloader = DataLoader(db_val, batch_size=1, shuffle=False, num_workers=4, pin_memory=True, worker_init_fn=worker_init_fn)
    if args.n_gpu > 1:
        model = nn.DataParallel(model)
    max_epoch = args.max_epochs
    max_iterations = args.max_epochs * len(trainloader)
    model.train()
    bce_loss_func = BCEWithLogitsLoss(reduction="mean")
    dice_loss_func = DiceLoss(to_onehot_y=False, sigmoid=True)
    optimizer = optim.SGD(model.parameters(), lr=base_lr, momentum=0.9, weight_decay=0.0001)
    # optimizer = torch.optim.AdamW(model.parameters(), lr=base_lr, weight_decay=0.0001)
    schedular = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer = optimizer, T_max= max_iterations)
    writer = SummaryWriter(snapshot_path + '/log')
    best_acc = 0
    iter_num = 0
    logging.info("{} iterations per epoch. {} max iterations ".format(len(trainloader), max_iterations))
    iterator = tqdm(range(max_epoch), ncols=70)
    for epoch_num in iterator:
        loss_ls = []
        for i_batch, sampled_batch in enumerate(trainloader):
            img_batch, mask_batch = sampled_batch["image"], sampled_batch["mask"]
            img_batch, mask_batch = img_batch.cuda(), mask_batch.cuda()
            mask_logits = model(img_batch)
            bce_loss = bce_loss_func(mask_logits, mask_batch.float())
            dice_loss = dice_loss_func(mask_logits, mask_batch)
            loss = 0.1 * bce_loss + 0.9 * dice_loss
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            loss_ls.append(loss.item())
            iter_num = iter_num + 1
            writer.add_scalar('info/total_loss', loss, iter_num)
            logging.info('iteration %d : bce_loss : %f, dice_loss : %f' % (iter_num, bce_loss.item(), dice_loss.item()))
            schedular.step()
        logging.info('epoch %d : loss : %f' % (epoch_num, np.mean(loss_ls)))
        if (epoch_num + 1) % args.val_every == 0:
            model.eval()
            val_acc = val_epoch(model, valloader)
            model.train()
            epoch_time = time.time()
            print(
                "Final validation stats {}/{}".format(epoch_num, args.max_epochs - 1),
                ", ITR Accuracy:",
                val_acc[0],
                # ", PTR Accuracy:",
                # val_acc[1],
                # ", PPR Accuracy:",
                # val_acc[2],
                ", time {:.2f}s".format(time.time() - epoch_time),

            )
            writer.add_scalar("Mean_ITR_Accuracy", val_acc[0], epoch_num)
            # writer.add_scalar("Mean_PTR_Accuracy", val_acc[1], epoch_num)
            # writer.add_scalar("Mean_PPR_Accuracy", val_acc[2], epoch_num)
            logging.info('epoch %d : ITR_DICE : %2f' % (epoch_num, val_acc[0]))
            mean_val_acc = np.mean(val_acc)
            if epoch_num > int(max_epoch / 2) and mean_val_acc > best_acc:
                best_acc = mean_val_acc
                save_mode_path = os.path.join(snapshot_path, 'modal' + '.pth')
                torch.save(model.state_dict(), save_mode_path)
                logging.info("save model to {}".format(save_mode_path))
        if epoch_num == max_epoch - 1:
            save_mode_path = os.path.join(snapshot_path, 'modal_final' + '.pth')
            torch.save(model.state_dict(), save_mode_path)
            logging.info("save model to {}".format(save_mode_path))

    writer.close()
    return "Training Finished!"

def val_epoch(model, data_loader):
    dice_acc_func = DiceMetric(include_background=True, reduction=MetricReduction.MEAN_BATCH)
    with torch.no_grad():
        for i_batch, sampled_batch in enumerate(data_loader):
            img_batch, mask_batch = sampled_batch["image"], sampled_batch["mask"]
            img_batch, mask_batch = img_batch.cuda(), mask_batch.cuda()
            mask_logits = model(img_batch)
            mask_logits_ls = decollate_batch(mask_logits)
            mask_batch_ls = decollate_batch(mask_batch)
            pred_mask_ls = [mask_logits_ls[i] > 0 for i in range(len(mask_logits_ls))]
            dice_acc_func(y_pred=pred_mask_ls, y=mask_batch_ls)
        dice_acc = dice_acc_func.aggregate().cpu().numpy()
        dice_acc_func.reset()

    return dice_acc