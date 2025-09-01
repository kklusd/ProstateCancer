import json
import os
import numpy as np
def json_gen(data_root, cross_num):
    data_root = data_root
    sample_ls = os.listdir(data_root)
    cross_num = cross_num
    fold_data_num = len(sample_ls) // cross_num
    data_json = {"training":[], "test": []}
    fold = 0
    data_count = 0
    for sample_name in sample_ls:
        sample_dict = {"data": sample_name, "fold": fold}
        data_json["training"].append(sample_dict)
        data_count += 1
        if data_count > fold_data_num and fold < cross_num - 1:
            data_count = 0
            fold += 1
    return data_json
if __name__ == '__main__':
    data_root = "../../npz_for_prostate"
    out_path = "../jsons"
    if not os.path.exists(out_path):
        os.makedirs(out_path)
    cross_num = 5
    data_json = json_gen(data_root, cross_num)
    out_file = os.path.join(out_path, "prostate_seg.json")
    with open(out_file, "w") as f:
        json.dump(data_json,f)
            

