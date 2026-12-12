import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[1]))
import os
from typing import Dict, Callable, Any
import torch
import numpy as np
import json
import argparse
from torchvision import transforms
from plot_multistyle_zc import MultiStyleZcEvaler

from common_func import (load_config_from_exp_name, record_num_list, EXP_ROOT, RandomGaussianBlur, make_dataset_trans,
                         find_optimal_checkpoint_num_by_train_config, solve_label_emb_one2one_matching)
from eval_plus_nd import (VQvaePlusEval, calc_one2one_plus_accu, calc_multi_emb_plus_accu, calc_emb_select_plus_accu,
                          calc_plus_z_self_cycle_consistency, calc_plus_z_mode_emb_label_cycle_consistency,
                          interpolate_plus_eval, calc_emb_select_plus_accu_debug)
from dataloader_plus import MultiImgDataset
from dataloader import SingleImgDataset, load_enc_eval_data_with_style
from torch.utils.data import ConcatDataset
from torch.utils.data import DataLoader
from two_dim_num_vis import MumEval
from eval.batch_other_task_eval_summary import ExpGroup, find_all_results, COMPARE_KEYS
from experiment_registry import resolve_experiment_name

EVAL_ITEM_PLUS = 'plus_eval_configs'
EVAL_ITEM_MATCHING_RATE = 'emb_matching_rate_configs'
EVAL_ITEM_ORDERLINESS = 'orderliness_configs'
EVAL_ITEM_INTERPOLATE = 'interpolate_configs'
EVAL_ITEM_SUBTRACTION = 'substraction_configs'

EXP_NUM_LIST = [str(i) for i in range(1, 21)]
# EXP_NUM_LIST = ['1']
EXP_NAME_LIST = [
    "eastern_tally_elpis",
    "eastern_tally_no_symmetry",
    "eastern_tally_full_data",
    "eastern_tally_recon_only",
    "western_tally_elpis",
    "western_tally_no_symmetry",
    "western_tally_full_data",
    "western_tally_recon_only",
    "multistyle_elpis",
    "multistyle_no_symmetry",
    "dots_elpis",
    "dots_fullsymm_assoc",
    "dots_no_symmetry",
    "dots_mixed_order",
    "dots_order_a",
    "dots_order_b",
    "multistyle_full_data",
    "dots_full_data",
    "dots_recon_only",
    "multistyle_recon_only",
    "blurred_dots_elpis",
    "blurred_dots_full_data",
    "blurred_dots_no_symmetry",
    "blurred_dots_recon_only",
]
EVAL_TERMS = [
    EVAL_ITEM_PLUS,
    EVAL_ITEM_MATCHING_RATE,
    EVAL_ITEM_ORDERLINESS,
    EVAL_ITEM_INTERPOLATE,
    EVAL_ITEM_SUBTRACTION,
]


def make_data_loader(sub_cfg: Dict[str, Any],
                     dataset_cls: Callable[..., Any], shuffle: bool = False) -> DataLoader:
    aug_t = sub_cfg.get('augment_times', 1)
    path_list = sub_cfg['eval_set_path_list']
    is_blur = sub_cfg.get('is_blur', False)
    blur_cfg = sub_cfg.get('blur_config', {})
    trans = make_dataset_trans(is_blur, blur_cfg)
    # 如果有多个 set_path, 创建多个 dataset 并合并
    datasets = ConcatDataset([dataset_cls(path, augment_times=aug_t, transform=trans)
                              for path in path_list])
    data_loader = DataLoader(datasets, batch_size=128, shuffle=shuffle)
    return data_loader


def find_ckpt(config, exp_path, sub_exp):
    eval_config = config['eval_config']
    optimal_checkpoint_finding_config = eval_config['optimal_checkpoint_finding_config']
    sub_exp_path = os.path.join(exp_path, sub_exp)
    optimal_checkpoint_num = find_optimal_checkpoint_num_by_train_config(sub_exp_path, config,
                                                                         optimal_checkpoint_finding_config)
    print(f'Optimal checkpoint number for {sub_exp}: {optimal_checkpoint_num}')
    checkpoint_path = os.path.join(exp_path, sub_exp, f'checkpoint_{optimal_checkpoint_num}.pt')
    return checkpoint_path


def find_all_ckpts(config, exp_path):
    ckpt_list = []
    for sub_exp in EXP_NUM_LIST:
        checkpoint_path = find_ckpt(config, exp_path, sub_exp)
        ckpt_list.append(checkpoint_path)
    return ckpt_list


def save_all_results(pipline_dir, all_results, all_ckpts, std_ddof=1):
    # save all_results to json
    result_path = os.path.join(pipline_dir, 'all_results.json')
    with open(result_path, 'w') as f:
        json.dump(all_results, f, indent=4)

    all_results_summary = {}
    for key, value in all_results.items():
        all_results_summary[key] = {
            'value': f'{round(np.mean(value), 2)} \\pm {round(np.std(value, ddof=std_ddof), 2)}',
            'mean': np.mean(value),
            'std': np.std(value, ddof=std_ddof),
            'max': np.max(value),
            'min': np.min(value),
            'count': len(value),
        }
    summary_path = os.path.join(pipline_dir, 'all_results_summary.json')
    with open(summary_path, 'w') as f:
        json.dump(all_results_summary, f, indent=4)

    all_results_details = {
        'ckpts': [f'exp_{sub_exp}: {os.path.basename(ckpt)}' for sub_exp, ckpt in zip(EXP_NUM_LIST, all_ckpts)]}
    for key, value in all_results.items():
        all_results_details[key] = [f'exp_{sub_exp}: {round(v, 3)}' for sub_exp, v in zip(EXP_NUM_LIST, value)]
    details_path = os.path.join(pipline_dir, 'all_results_details.json')
    with open(details_path, 'w') as f:
        json.dump(all_results_details, f, indent=4)


def pipeline_eval(exp_name: str, selected_run=None):
    exp_name = resolve_experiment_name(exp_name)
    exp_path = os.path.join(EXP_ROOT, exp_name)
    config = load_config_from_exp_name(exp_name)
    if 'eval_config' not in config and config.get('is_random_split_data'):
        raise ValueError('Use --addition-sweep for a sweep-only configuration.')
    eval_config = config['eval_config']
    pipeline_dir = os.path.join(exp_path, eval_config['pipeline_result_path'])
    os.makedirs(pipeline_dir, exist_ok=True)
    if 'matched_pairs' in eval_config:
        from eval_matched_pairs import evaluate_run
        task, = load_config_from_exp_name(exp_name, config_name='other_tasks_config')
        runs = [selected_run] if selected_run else range(1, config.get('num_repeats', 20) + 1)
        all_ckpts = [find_ckpt(config, exp_path, str(run)) for run in runs]
        rows = []
        for run, ckpt in zip(runs, all_ckpts):
            row = evaluate_run(config, run, Path(ckpt), task)
            path = Path(pipeline_dir) / f'run_{run:02d}.json'
            temp = path.with_suffix('.tmp')
            temp.write_text(json.dumps(row, separators=(',', ':'), allow_nan=False))
            temp.replace(path)
            rows.append(row)
        if selected_run:
            return
        metrics = {key: [r[key] for r in rows] for key in
                   ('heldout_hard', 'interpolation_train_neighbors_hard', 'orderliness')}
        metrics['subtraction_final'] = [r['subtraction_correct']/r['subtraction_total'] for r in rows]
        save_all_results(pipeline_dir, metrics, all_ckpts, std_ddof=1)
        return
    if selected_run:
        raise ValueError('--run is available for matched pairs and addition sweeps')
    all_results = {}
    all_ckpts = find_all_ckpts(config, exp_path)

    # eval substraction
    if EVAL_ITEM_SUBTRACTION in EVAL_TERMS:
        OTHER_TASK_EXP_NUM_LIST = [1]
        subtraction_means = []
        name = 'substraction_one'
        eg = ExpGroup(
            exp_name=exp_name,
            exp_alias='N/A',
            sub_exp=[i for i in range(1, 21)],
            record_name="minus_16_1.1_eval_record.txt",
            is_load_record=False
        )
        result = find_all_results(eg, OTHER_TASK_EXP_NUM_LIST)
        subtraction_means = result[0]  # Assuming we're interested in the first key (e.g., accuracy)
        all_results[name] = subtraction_means

    # eval plus accu
    if eval_config.get(EVAL_ITEM_PLUS) is not None and EVAL_ITEM_PLUS in EVAL_TERMS:
        plus_evaler = VQvaePlusEval(config)
        plus_eval_configs = eval_config['plus_eval_configs']
        for sub_config in plus_eval_configs:
            name = sub_config['name']
            data_loader = make_data_loader(sub_config, MultiImgDataset)
            one2n_accu_result_name = f"{name}_one2n_accu"
            one2one_accu_result_name = f"{name}_one2one_accu"
            one2n_accu_result_name_cycle = f"{name}_one2n_accu_cycle"
            one2one_accu_result_name_cycle = f"{name}_one2one_accu_cycle"
            emb_select_accu_result_name = f"{name}_emb_select_accu"
            emb_select_accu_cycle_result_name = f"{name}_emb_select_accu_cycle"
            emb_self_consistency_result_name = f"{name}_emb_self_consistency"
            emb_label_consistency_result_name = f"{name}_emb_label_consistency"
            z_c_recognition_rate_result_name = f"{name}_z_c_recognition_rate"
            z_c_cycle_recognition_rate_result_name = f"{name}_z_c_cycle_recognition_rate"
            one2n_accu_list = []
            one2n_accu_list_cycle = []
            one2one_accu_list = []
            one2one_accu_list_cycle = []
            emb_select_accu_list = []
            emb_select_accu_cycle_list = []
            emb_self_consistency_list = []
            emb_label_consistency_list = []
            z_c_recognition_rate_list = []
            z_c_cycle_recognition_rate_list = []
            for sub_exp, ckpt_path in zip(EXP_NUM_LIST, all_ckpts):
                plus_evaler.reload_model(ckpt_path)
                all_enc_z, all_plus_z = plus_evaler.load_plusZ_eval_data(data_loader)

                # # debug emb select accu
                # debug_save_dir = os.path.join(pipeline_dir, f'debug_emb_select_accu_{sub_exp}')
                # os.makedirs(debug_save_dir, exist_ok=True)
                # emb_select_accu, emb_select_accu_cycle = calc_emb_select_plus_accu_debug(all_enc_z, all_plus_z, plus_evaler.model, debug_save_dir)
                # emb_select_accu_list.append(emb_select_accu)
                # emb_select_accu_cycle_list.append(emb_select_accu_cycle)

                # 计算 emb select accu
                emb_select_accu, emb_select_accu_cycle, _, _ = calc_emb_select_plus_accu(all_enc_z, all_plus_z)
                emb_select_accu_list.append(emb_select_accu)
                emb_select_accu_cycle_list.append(emb_select_accu_cycle)
                # 计算 one2n accu
                one2n_accu, one2n_accu_cycle = calc_multi_emb_plus_accu(all_enc_z, all_plus_z)
                one2n_accu_list.append(one2n_accu)
                one2n_accu_list_cycle.append(one2n_accu_cycle)
                # 计算 one2one accu
                one2one_accu, one2one_accu_cycle = calc_one2one_plus_accu(all_enc_z, all_plus_z)
                one2one_accu_list.append(one2one_accu)
                one2one_accu_list_cycle.append(one2one_accu_cycle)
                # 计算 emb self consistency
                emb_self_consistency_list.append(calc_plus_z_self_cycle_consistency(all_plus_z))
                # 计算 emb label consistency 和 z_c recognition rate
                emb_label_consistency, z_c_recognition_rate, z_c_cycle_recognition_rate = (
                    calc_plus_z_mode_emb_label_cycle_consistency(all_enc_z, all_plus_z))
                emb_label_consistency_list.append(emb_label_consistency)
                z_c_recognition_rate_list.append(z_c_recognition_rate)
                z_c_cycle_recognition_rate_list.append(z_c_cycle_recognition_rate)
            all_results[one2n_accu_result_name] = one2n_accu_list
            all_results[one2one_accu_result_name] = one2one_accu_list
            all_results[one2n_accu_result_name_cycle] = one2n_accu_list_cycle
            all_results[one2one_accu_result_name_cycle] = one2one_accu_list_cycle
            all_results[emb_select_accu_result_name] = emb_select_accu_list
            all_results[emb_select_accu_cycle_result_name] = emb_select_accu_cycle_list
            all_results[emb_self_consistency_result_name] = emb_self_consistency_list
            all_results[emb_label_consistency_result_name] = emb_label_consistency_list
            all_results[z_c_recognition_rate_result_name] = z_c_recognition_rate_list
            all_results[z_c_cycle_recognition_rate_result_name] = z_c_cycle_recognition_rate_list

    # eval matching rate
    if eval_config.get(EVAL_ITEM_MATCHING_RATE) is not None and EVAL_ITEM_MATCHING_RATE in EVAL_TERMS:
        mr_evaler = MultiStyleZcEvaler(config)
        emb_matching_rate_configs = eval_config['emb_matching_rate_configs']
        for sub_config in emb_matching_rate_configs:
            name = sub_config['name']
            data_loader = make_data_loader(sub_config, SingleImgDataset)
            one2n_matching_rate_list = []
            one2one_matching_rate_list = []
            for sub_exp, ckpt_path in zip(EXP_NUM_LIST, all_ckpts):
                mr_evaler.reload_model(ckpt_path)
                num_z, num_labels, colors, shapes = load_enc_eval_data_with_style(
                    data_loader,
                    lambda x: mr_evaler.model.find_indices(
                        mr_evaler.model.batch_encode_to_z(x)[0],
                        True, False
                    )
                )
                num_emb_idx = [x[0] for x in num_z.detach().cpu().numpy()]
                one2n_match_rate = mr_evaler.calc_emb_matching_score(num_emb_idx, num_labels)
                one2n_matching_rate_list.append(one2n_match_rate)
                one2one_matching_rate = solve_label_emb_one2one_matching(num_emb_idx, num_labels)[1]
                one2one_matching_rate_list.append(one2one_matching_rate)
            all_results[f'{name}_one2n'] = one2n_matching_rate_list
            all_results[f'{name}_one2one'] = one2one_matching_rate_list

    # eval orderliness
    if eval_config.get(EVAL_ITEM_ORDERLINESS) is not None and EVAL_ITEM_ORDERLINESS in EVAL_TERMS:
        orderliness_evaler = MumEval(config, None)
        orderliness_configs = eval_config['orderliness_configs']
        for sub_config in orderliness_configs:
            name = sub_config['name']
            img_dir_path = os.path.join(pipeline_dir, sub_config['img_dir_name'])
            os.makedirs(img_dir_path, exist_ok=True)
            data_loader = make_data_loader(sub_config, SingleImgDataset)
            orderliness_list = []
            for sub_exp, ckpt_path in zip(EXP_NUM_LIST, all_ckpts):
                img_path = os.path.join(img_dir_path, f'{sub_exp}.png')
                orderliness_evaler.reload_model(ckpt_path)
                # plot_num_position_in_two_dim_repr 默认画图，消除边距且去掉坐标轴
                nna_score = orderliness_evaler.num_eval_two_dim(data_loader, img_path)
                orderliness_list.append(nna_score)
            all_results[f'{name}'] = orderliness_list

    # eval interpolate
    if eval_config.get(EVAL_ITEM_INTERPOLATE) is not None and EVAL_ITEM_INTERPOLATE in EVAL_TERMS:
        interpolate_configs = eval_config['interpolate_configs']
        interpolate_evaler = VQvaePlusEval(config)
        for sub_config in interpolate_configs:
            name = sub_config['name']
            data_loader = make_data_loader(sub_config, MultiImgDataset)
            itp_modedict_name = f"{name}_modedict"
            itp_cycle_modedict_name = f"{name}_cycle_modedict"
            itp_selection_name = f"{name}_selection"
            itp_cycle_selection_name = f"{name}_cycle_selection"
            itp_score_modedict_list = []
            itp_cycle_score_modedict_list = []
            itp_score_selection_list = []
            itp_cycle_score_selection_list = []
            for sub_exp, ckpt_path in zip(EXP_NUM_LIST, all_ckpts):
                interpolate_evaler.reload_model(ckpt_path)
                all_enc_z, all_plus_z = interpolate_evaler.load_plusZ_eval_data(data_loader)
                # 计算 interpolate
                itp_score_modedict, itp_cycle_score_modedict, itp_score_selection, itp_cycle_score_selection  = interpolate_plus_eval(interpolate_evaler.model,
                                                                   all_enc_z, all_plus_z,
                                                                   sub_config.get('interpolate_num', 10))
                itp_score_modedict_list.append(itp_score_modedict)
                itp_cycle_score_modedict_list.append(itp_cycle_score_modedict)
                itp_score_selection_list.append(itp_score_selection)
                itp_cycle_score_selection_list.append(itp_cycle_score_selection)
            all_results[itp_modedict_name] = itp_score_modedict_list
            all_results[itp_cycle_modedict_name] = itp_cycle_score_modedict_list
            all_results[itp_selection_name] = itp_score_selection_list
            all_results[itp_cycle_selection_name] = itp_cycle_score_selection_list

    # save all_results to json
    save_all_results(pipeline_dir, all_results, all_ckpts)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Evaluate selected experiments; defaults to all 24 retained runs.')
    parser.add_argument('run_names', nargs='*', help='Canonical experiment names or historical aliases.')
    parser.add_argument('--run', type=int, choices=range(1, 21))
    parser.add_argument('--addition-sweep', action='store_true')
    parser.add_argument('--checkpoint-index', type=Path, help='Require the original sweep snapshots and verify their hashes.')
    args = parser.parse_args()
    if (args.run or args.addition_sweep) and not args.run_names:
        parser.error('Supply an experiment name')
    if args.checkpoint_index and not args.addition_sweep:
        parser.error('--checkpoint-index requires --addition-sweep')
    with torch.no_grad():
        for name in args.run_names or EXP_NAME_LIST:
            exp_name = resolve_experiment_name(name)
            if args.addition_sweep:
                from eval_matched_pairs import addition_sweep
                addition_sweep(load_config_from_exp_name(exp_name), Path(EXP_ROOT) / exp_name,
                               args.checkpoint_index, args.run)
            else:
                pipeline_eval(exp_name, args.run)
        print("Pipeline evaluation completed.")
