import argparse
import logging
import os
import random
import numpy as np
import torch
import torch.backends.cudnn as cudnn
from networks.res_fpn_seg import ResFpnSeg
from trainer_seg import trainer_prostate

parser = argparse.ArgumentParser()
parser.add_argument('--root_path', type=str,
                    default='../npz_for_prostate', help='root dir for data')
parser.add_argument('--dataset', type=str,
                    default='Prostate', help='experiment_name')
parser.add_argument('--json_path', type=str,
                    default='./jsons/prostate_seg.json', help='json dir')
parser.add_argument('--fold', type=int,
                    default=0, help='Cross validation!')
parser.add_argument('--max_epochs', type=int,
                    default=150, help='maximum epoch number to train')
parser.add_argument('--batch_size', type=int,
                    default=2, help='batch_size per gpu')
parser.add_argument('--n_gpu', type=int, default=4, help='total gpu')
parser.add_argument('--deterministic', type=int,  default=1,
                    help='whether use deterministic training')
parser.add_argument('--base_lr', type=float,  default=0.01,
                    help='segmentation network learning rate')
parser.add_argument('--img_size', type=int,
                    default=128, help='input patch size of network input')
parser.add_argument('--d_model', type=int, default=256, help="Channels of FPN neck")
parser.add_argument('--out_channels', type=int, default=3, help="Mask channels")
parser.add_argument('--seed', type=int,
                    default=1234, help='random seed')
parser.add_argument('--backbone', type=str,
                    default='resnet18', help='select one vit model')
parser.add_argument('--roi_type', default="combined", 
                    type=str, help="Roi type")
parser.add_argument('--image_modal', default="dwi", type=str, help="Modality of imput image")
parser.add_argument("--val_every", default=10, type=int, help="Validation after several epochs")
args = parser.parse_args()


if __name__ == "__main__":
    if not args.deterministic:
        cudnn.benchmark = True
        cudnn.deterministic = False
    else:
        cudnn.benchmark = False
        cudnn.deterministic = True

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed(args.seed)
    dataset_name = args.dataset
    dataset_config = {
        'Prostate': {
            'root_path': '../npz_for_prostate',
            'json_path': './jsons/prostate_seg.json'
        },
    }
    args.root_path = dataset_config[dataset_name]['root_path']
    args.json_path = dataset_config[dataset_name]['json_path']
    if args.roi_type == "itr":
        args.out_channels = 1
    elif args.roi_type == "ptr":
        args.out_channels = 2
    else:
        args.out_channels = 3
    args.exp = 'TU_' + dataset_name + str(args.img_size)
    snapshot_path = "./model/{}/{}".format(args.exp, 'TU')
    snapshot_path = snapshot_path + '_' + args.image_modal + '_' + args.roi_type
    snapshot_path += '_' + args.backbone
    snapshot_path = snapshot_path + '_epo' +str(args.max_epochs)
    snapshot_path = snapshot_path+'_bs'+ str(args.batch_size)
    snapshot_path = snapshot_path + '_lr' + str(args.base_lr)
    snapshot_path = snapshot_path + '_'+ str(args.img_size)
    snapshot_path = snapshot_path + '_s'+ str(args.seed)
    snapshot_path = snapshot_path + '_f'+ str(args.fold)
    if not os.path.exists(snapshot_path):
        os.makedirs(snapshot_path)
    net = ResFpnSeg(img_size=args.img_size, d_model=args.d_model, backbone=args.backbone, 
                    out_channels=args.out_channels).cuda()
    

    trainer = {'Prostate': trainer_prostate}
    trainer[dataset_name](args, net, snapshot_path)