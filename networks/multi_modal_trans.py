import torch
import torch.nn as nn
import torch.nn.functional as F
import copy
from .resnet2d import resnet34
from .transformer_encoder import TransEncoder

class MultiModalTrans(nn.Module):
    def __init__(self, slice_num, cli_in_features, cli_out_features, 
                    num_heads, num_layers, d_ff, dropout, with_clinical,
                    pretrained_t2_path=None,
                    pretrained_dwi_path=None):
        super(MultiModalTrans, self).__init__()
        self.slice_num = slice_num
        self.max_seq_length = 12
        self.img_dim = 384
        self.clinical_dim = cli_out_features
        self.with_clinical = with_clinical
        resnet= resnet34(in_channels=3)
        if pretrained_dwi_path is not None:
            state_dict = torch.load(pretrained_dwi_path)
            new_state_dict = resnet.state_dict()
            for k, v in state_dict.items():
                new_k = k.replace("module.resnet.", "")
                if new_k in new_state_dict:
                    new_state_dict[new_k] = v
            del state_dict
            resnet.load_state_dict(new_state_dict, strict=True)
            self.dwi_extractor = copy.deepcopy(resnet)
            for param in self.dwi_extractor.named_parameters():
                if "layer4" in param[0]:
                    param[1].requires_grad = True
                else:
                    param[1].requires_grad = False
        else:
            self.dwi_extractor = copy.deepcopy(resnet)
        
        if pretrained_t2_path is not None:
            state_dict = torch.load(pretrained_t2_path)
            new_state_dict = resnet.state_dict()
            for k, v in state_dict.items():
                new_k = k.replace("module.resnet.", "")
                if new_k in new_state_dict:
                    new_state_dict[new_k] = v
            del state_dict
            resnet.load_state_dict(new_state_dict, strict=True)
            self.t2_extractor = copy.deepcopy(resnet)
            for param in self.t2_extractor.named_parameters():
                if "layer4" in param[0]:
                    param[1].requires_grad = True
                else:
                    param[1].requires_grad = False
        else:
            self.t2_extractor = copy.deepcopy(resnet)

        self.img_fusion = nn.Sequential(nn.Conv2d(in_channels=1024, 
                                                  out_channels=2 * self.img_dim,
                                                  kernel_size=3, 
                                                  stride=1,
                                                  padding=1),
                                        nn.PReLU(),
                                        nn.BatchNorm2d(num_features=2 * self.img_dim),
                                        nn.Dropout(p=dropout),
                                        nn.Conv2d(in_channels=2 * self.img_dim, 
                                                  out_channels=self.img_dim,
                                                  kernel_size=3, 
                                                  stride=1,
                                                  padding=1),)
        # self.spacing_embedding = nn.Embedding(slice_num, embedding_dim=self.clinical_dim)
        # self.spacing_norm = nn.LayerNorm(normalized_shape=self.clinical_dim)
        if self.with_clinical:
            self.clinical_linear = nn.Sequential(nn.Linear(cli_in_features, 2 * cli_in_features),
                                                nn.PReLU(),
                                                nn.BatchNorm1d(num_features=2 * cli_in_features),
                                                nn.Dropout(p=dropout),
                                                nn.Linear(2 * cli_in_features, cli_out_features))
            self.prediction_fc = nn.Sequential(nn.Linear(self.img_dim + self.clinical_dim, (self.img_dim+ self.clinical_dim) // 8),
                                        nn.PReLU(),
                                        nn.BatchNorm1d(num_features=(self.img_dim+ self.clinical_dim) // 8),
                                        nn.Dropout(p=dropout),
                                        nn.Linear((self.img_dim+ self.clinical_dim) // 8, 1))
        else:
            self.prediction_fc = nn.Sequential(nn.Linear(self.img_dim, self.img_dim // 8),
                                        nn.PReLU(),
                                        nn.BatchNorm1d(num_features=(self.img_dim) // 8),
                                        nn.Dropout(p=dropout),
                                        nn.Linear(self.img_dim // 8, 1))
        self.trans_encoder = TransEncoder(d_model=self.img_dim, max_seq_length=self.max_seq_length,
                                num_heads=num_heads, num_layers=num_layers,
                                d_ff=d_ff, dropout=dropout)
        self.pool = nn.AdaptiveAvgPool2d(output_size=(1,1))
    
    def forward(self, dwi_img, t2_img, clinical):
        dwi_img = dwi_img.permute(0, 3, 1, 2).contiguous()
        b, d, w, h = dwi_img.shape
        dwi_img = dwi_img.view(b * d, w, h)
        dwi_img = dwi_img.unsqueeze(1).repeat(1, 3, 1, 1)
        _, _, _, dwi_feature = self.dwi_extractor(dwi_img)


        t2_img = t2_img.permute(0, 3, 1, 2).contiguous()
        t2_img = t2_img.view(b * d, w, h)
        t2_img = t2_img.unsqueeze(1).repeat(1, 3, 1, 1)
        _, _, _, t2_feature = self.t2_extractor(t2_img)

        img_feature = torch.cat([dwi_feature, t2_feature], dim=1)
        img_feature = self.img_fusion(img_feature)
        img_feature = self.pool(img_feature)
        img_feature = torch.flatten(img_feature, 1)
        
        img_feature = img_feature.view(b, d, -1)
        _, s_f, c_f = img_feature.shape


        
        atten_feature = self.trans_encoder(img_feature)[:, 0, :]
        if self.with_clinical:
            clinical_feature = self.clinical_linear(clinical)
            fusion_feature = torch.cat([atten_feature, clinical_feature], dim=1)
        else:
            fusion_feature = atten_feature
        out_put = self.prediction_fc(fusion_feature)
        return out_put