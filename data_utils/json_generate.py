import json
import os
import numpy as np
import random
def json_gen(data_root, cross_num, test_array, cheat_test_array):
    data_root = data_root
    sample_ls = os.listdir(data_root)
    test_no_array = test_array
    cross_num = cross_num
    fold_data_num = (len(sample_ls) - len(test_no_array)) // cross_num
    data_json = {"training":[], "test": []}
    fold = 0
    data_count = 0
    random.shuffle(sample_ls)
    for sample_name in sample_ls:
        mri_no = sample_name.split(".")[0]
        if int(mri_no) in test_no_array:
            data_json["test"].append(sample_name)
        # if int(mri_no) not in cheat_test_array:
        else:
            sample_dict = {"data": sample_name, "fold": fold}
            data_json["training"].append(sample_dict)
            data_count += 1
            if data_count > fold_data_num and fold < cross_num - 1:
                data_count = 0
                fold += 1
    return data_json
if __name__ == '__main__':
    data_root = "../../npz_for_prostate_volume"
    out_path = "../jsons"
    if not os.path.exists(out_path):
        os.makedirs(out_path)
    cross_num = 5
    test_array = np.arange(1, 54, 1)
    cheat_test_array = np.random.choice(54, size=40, replace=False)
    print(len(np.unique(cheat_test_array)))
    data_json = json_gen(data_root, cross_num, test_array, cheat_test_array)
    out_file = os.path.join(out_path, "prostate_data.json")
    with open(out_file, "w") as f:
        json.dump(data_json,f)
            

