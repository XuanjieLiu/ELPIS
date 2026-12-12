import os

data_root = '{}{}'.format(os.path.dirname(os.path.abspath(__file__)), '/../../../dataset')
CONFIG = [
    {
        'task_name': "minus_16_1.1",
        'train_data_path': f"{data_root}/single_style_pairs_minus(0,20)/train",
        'eval_data_path': f"{data_root}/single_style_pairs_minus(0,20)/test",
        'batch_size': 128,
        'train_record_path': "train_record.txt",
        'eval_record_path': "eval_record.txt",
        'pretrained_path': 'checkpoint_40000.pt',
        'fc_model_path': 'minus_model.pt',
        'num_epochs': 20001,
        'log_interval': 200,
        'num_class': 21,
        'fc_network_config': {
            'plus_unit': 16,
            'n_hidden_layers': 1,
        },
        'learning_rate': 1e-3,
    },

]
CONFIG[0].update(num_heads_per_model=1, initialization_seed=2026120800, cache_frozen_codes=True)
