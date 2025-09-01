import argparse
import logging
import os
import random
import numpy as np
import torch
import torch.backends.cudnn as cudnn
from networks.multi_modal_trans import MultiModalTrans
from trainer import trainer_prostate

parser = argparse.ArgumentParser()
parser.add_argument('--root_path', type=str,
                    default='../npz_for_prostate', help='root dir for data')
parser.add_argument('--dataset', type=str,
                    default='Prostate', help='experiment_name')
parser.add_argument('--json_path', type=str,
                    default='./jsons/prostate_data.json', help='json dir')
parser.add_argument('--fold', type=int,
                    default=0, help='Cross validation!')
parser.add_argument('--max_epochs', type=int,
                    default=150, help='maximum epoch number to train')
parser.add_argument('--batch_size', type=int,
                    default=19, help='batch_size per gpu')
parser.add_argument('--n_gpu', type=int, default=4, help='total gpu')
parser.add_argument('--deterministic', type=int,  default=1,
                    help='whether use deterministic training')
parser.add_argument('--base_lr', type=float,  default=0.001,
                    help='segmentation network learning rate')
parser.add_argument('--img_size', type=int,
                    default=128, help='input patch size of network input')
parser.add_argument('--seed', type=int,
                    default=3407, help='random seed')
parser.add_argument('--resnet_name', type=str,
                    default='resnet34', help='select one vit model')
parser.add_argument('--roi_type', default="combined", 
                    type=str, help="Roi type")
parser.add_argument('--slice_num', default=12, 
                    type=int, help="Slice number per MRI volume")
parser.add_argument('--cli_in_features', default=19, 
                    type=int, help="Initial dim of clinical data")
parser.add_argument('--cli_out_features', default=128, 
                    type=int, help="Embedding dim of clinical data")
parser.add_argument('--num_heads', default=4, 
                    type=int, help="Head number for multi-head attention")
parser.add_argument('--num_layers', default=3, 
                    type=int, help="Layer number for tranformer encoder")
parser.add_argument('--d_ff', default=512, 
                    type=int, help="Dimension of hidden layer of MLP for transformer")
parser.add_argument('--dropout_rate', default=0.2, 
                    type=float, help="Probability to dropout")
parser.add_argument("--with_clinical", action="store_true", help="use clinical data or not")
parser.add_argument("--val_every", default=5, type=int, help="Validation after several epochs")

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
            'root_path': '../npz_for_prostate_volume',
            'json_path': './jsons/prostate_data.json'
        },
    }
    args.root_path = dataset_config[dataset_name]['root_path']
    args.json_path = dataset_config[dataset_name]['json_path']
    args.is_pretrain = True
    args.exp = 'TU_' + dataset_name + str(args.img_size)
    snapshot_path = "./model/{}/{}".format(args.exp, 'TU')
    snapshot_path = snapshot_path + '_' + args.roi_type
    if args.with_clinical:
        snapshot_path += '_clinical'
    snapshot_path += '_' + args.resnet_name
    snapshot_path = snapshot_path + '_epo' +str(args.max_epochs)
    snapshot_path = snapshot_path+'_bs'+str(args.batch_size)
    snapshot_path = snapshot_path + '_lr' + str(args.base_lr)
    snapshot_path = snapshot_path + '_'+str(args.img_size)
    snapshot_path = snapshot_path + '_s'+str(args.seed)
    # snapshot_path = snapshot_path + '_f'+str(args.fold)
    snapshot_path = snapshot_path + '_test'
    if not os.path.exists(snapshot_path):
        os.makedirs(snapshot_path)
    if args.is_pretrain:
        if args.roi_type == "itr":
            args.pretrained_dwi_path = "model/TU_Prostate128/TU_dwi_itr_resnet34_epo300_bs16_lr0.01_128_s1234_f0/modal.pth"
            args.pretrained_t2_path = "model/TU_Prostate128/TU_t2_itr_resnet34_epo300_bs16_lr0.01_128_s1234_f0/modal.pth"
        elif args.roi_type == "ptr":
            args.pretrained_dwi_path = "model/TU_Prostate128/TU_dwi_ptr_resnet34_epo300_bs16_lr0.01_128_s1234_f0/modal.pth"
            args.pretrained_t2_path = "model/TU_Prostate128/TU_t2_ptr_resnet34_epo300_bs16_lr0.01_128_s1234_f0/modal.pth"
        else:
            args.pretrained_dwi_path = "model/TU_Prostate128/TU_dwi_ppr_resnet34_epo300_bs16_lr0.01_128_s1234_f0/modal.pth"
            args.pretrained_t2_path = "model/TU_Prostate128/TU_t2_ppr_resnet34_epo300_bs16_lr0.01_128_s1234_f0/modal.pth"
    
    else:
        args.pretrained_dwi_path = None
        args.pretrained_t2_path = None
    
    net = MultiModalTrans(slice_num=args.slice_num, cli_in_features=args.cli_in_features,
                          cli_out_features=args.cli_out_features, num_heads=args.num_heads,
                          num_layers=args.num_layers, d_ff=args.d_ff,
                          dropout=args.dropout_rate,
                          with_clinical=args.with_clinical,
                          pretrained_dwi_path=args.pretrained_dwi_path,
                          pretrained_t2_path=args.pretrained_t2_path
                          ).cuda()
    

    trainer = {'Prostate': trainer_prostate}
    trainer[dataset_name](args, net, snapshot_path)