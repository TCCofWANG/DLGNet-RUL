"""
We adopt the hyper-parameter settings either from the original papers or from the GNN_RUL_Benchmarking (https://github.com/Frank-Wang-oss/GNN_RUL_Benchmarking).
For the learning rate, we conduct a grid search over [0.05, 0.01, 0.005, 0.001, 0.0005, 0.0001] and report the best-performing configuration.
Nevertheless, the resulting settings may still not correspond to the optimal configuration for each method, as only a limited subset of hyper-parameters was tuned.
"""

def get_configs(dataset , dataset_id) :
    hparams_class = get_hparams_class ( dataset )
    hparams = hparams_class ( dataset_id )
    return hparams


def get_hparams_class(dataset_name) :
    """Return the algorithm class with the given name."""
    if dataset_name not in globals ( ) :
        raise NotImplementedError ( "Dataset not found: {}".format ( dataset_name ) )
    return globals ( )[dataset_name]


class CMAPSS ( ) :
    def __init__(self , dataset_id) :
        super ( CMAPSS , self ).__init__ ( )

        if dataset_id == 'FD001' :
            self.train_params = {
                'AGCNN' : {'train_epochs' : 300 , 'batch_size' : 128 , 'learning_rate' : 5e-3} ,
                'ASTGCNN' : {'train_epochs' : 300 , 'batch_size' : 128 , 'learning_rate' : 5e-4} ,
                'CDSG' : {'train_epochs' : 300 , 'batch_size' : 128 , 'learning_rate' : 1e-4} ,
                'DVGTformer' : {'train_epochs' : 300 , 'batch_size' : 128 , 'learning_rate' : 1e-4} ,
                'FC_STGNN' : {'train_epochs' : 300 , 'batch_size' : 128 , 'learning_rate' : 5e-2} ,
                'GRU_CM' : {'train_epochs' : 300 , 'batch_size' : 128 , 'learning_rate' : 1e-3} ,
                'HAGCN' : {'train_epochs' : 300 , 'batch_size' : 128 , 'learning_rate' : 5e-4 , 'alpha' : 100} ,
                'HierCorrPool' : {'train_epochs' : 300 , 'batch_size' : 128 , 'learning_rate' : 1e-4} ,
                'LOGO' : {'train_epochs' : 300 , 'batch_size' : 128 , 'learning_rate' : 5e-5 , 'theta' : 0.001} ,
                'ST_Conv' : {'train_epochs' : 300 , 'batch_size' : 128 , 'learning_rate' : 5e-3} ,
                'STAGNN' : {'train_epochs' : 300 , 'batch_size' : 128 , 'learning_rate' : 5e-4} ,
                'STFA' : {'train_epochs' : 300 , 'batch_size' : 128 , 'learning_rate' : 5e-4} ,
                'STGNN' : {'train_epochs' : 300 , 'batch_size' : 128 , 'learning_rate' : 1e-4} ,
                'Dual_Mixer':{'train_epochs' : 300 , 'batch_size' : 128 , 'learning_rate' : 5e-4} ,
                'DLGNet' : {'train_epochs' : 300 , 'batch_size' : 128 , 'learning_rate' : 1e-4},#1e-4__5e-3
                'DLGNet_best' : {'train_epochs' : 300 , 'batch_size' : 128 , 'learning_rate' : 5e-4},
                'DLGNet_woSHR' : {'train_epochs' : 300 , 'batch_size' : 128 , 'learning_rate' : 1e-4},
                'DLGNet_woGConv' : {'train_epochs' : 300 , 'batch_size' : 128 , 'learning_rate' : 1e-4},

            }

            self.alg_hparams = {
                'AGCNN' : {'num_nodes' : 14 ,'input_length' : 30 , 'hidden_dim' : [18, 20] , 'dropout' : 0.2, 'm':15, 'bidirectional': True, 'fcn_hidden_dim':[20,10]},
                'ASTGCNN' : {'num_nodes' : 14 , 'input_length' : 50 , 'encoder_out_dim' : 50 , 'output_dim' : 64, 'K' : 3, 'hidden_dim' :64} ,
                'CDSG' : {'num_nodes' : 14 ,'input_length' : 50 , 'hidden_dim' : 32 , 'dropout' : 0.1, 'patch_size':5, },
                'DVGTformer' : {'num_nodes' : 14 , 'input_length' : 50 , 'hidden_dim' : [144 , 248] , 'num_heads' : 4 , 'lambda_param' : 0.5 , 'd_ff' : [72 , 124] ,
                                'dropout' : 0.1 , 'num_blocks' : 3} ,
                'FC_STGNN' : {'patch_size' : 25 , 'num_patch' : 2 , 'encoder_time_out' : 27 , 'encoder_hidden_dim' : 8 , 'encoder_out_dim' : 32 , 'encoder_conv_kernel' : 2 ,
                              'hidden_dim' : 8 , 'num_sequential' : 6 , 'num_node' : 14 , 'num_windows' : 2} ,
                'GRU_CM' : {'num_nodes' : 14 , 'input_length' : 50 , 'hidden_dim' : 64} ,
                'HAGCN' : {'patch_size' : 10 , 'num_patch' : 5 , 'hidden_dim' : 64 , 'encoder_hidden_dim' : 60 , 'output_dim' : 32} ,
                'HierCorrPool' : {'patch_size' : 25 , 'num_patch' : 2 , 'input_dim' : 10 , 'hidden_dim' : 10 , 'embedding_dim' : 10 , 'num_nodes' : 14,
                                  'encoder_conv_kernel' : 8 , 'num_nodes_out' : 6} ,
                'LOGO' : {'patch_size' : 10 , 'num_patch' : 5 , 'num_nodes' : 14 , 'hidden_dim' : 8} ,
                'ST_Conv' : {'num_nodes' : 14 , 'input_length' : 50 , 'kernel_size' : 7, 'hidden_dim' :50} ,
                'STAGNN' : {'num_nodes' : 14 , 'input_length' : 50 , 'hidden_dim' : 64 , 'output_dim' : 10 , 'num_heads' : 3 , 'threshold' : 0} ,
                'STFA' : {'patch_size' : 2 , 'num_patch' : 25 , 'num_nodes' : 14 , 'hidden_dim' : 16 ,'output_dim' : 5 , 'encoder_hidden_dim' : 64 , 'num_heads' : 10 ,
                          'dropout' : 0.2 } ,
                'STGNN' : {'patch_size' : 50 , 'num_patch' : 1 , 'num_nodes' : 14 , 'hidden_dim' : 64 , 'K' : 3 , 'top_k' : 10} ,
                'Dual_Mixer':{'num_nodes' : 14 , 'input_length' : 30 , 'hidden_dim' : 32 , 'dropout' : 0.1},
                'DLGNet' : {'num_nodes' : 14 ,'input_length' : 50 , 'LCE_dim' : 8 , 'z_dim':1 , 'hidden_dim' : 32 , 'dropout' : 0.1},
                'DLGNet_best' : {'num_nodes' : 14 ,'input_length' : 50 , 'LCE_dim' : 8 , 'z_dim':1 , 'hidden_dim' : 48 , 'dropout' : 0.1},
                'TCC' : {'num_nodes' : 14 ,'input_length' : 50 , 'LCE_dim' : 10 , 'hidden_dim' : 32 , 'dropout' : 0.1},
            }

        elif dataset_id == 'FD002' :
            self.train_params = {
                'AGCNN' : {'train_epochs' : 300 , 'batch_size' : 128 , 'learning_rate' : 5e-4} ,
                'ASTGCNN' : {'train_epochs' : 300 , 'batch_size' : 128 , 'learning_rate' : 5e-2} ,
                'CDSG' : {'train_epochs' : 300 , 'batch_size' : 128 , 'learning_rate' : 5e-4} ,
                'DVGTformer' : {'train_epochs' : 300 , 'batch_size' : 128 , 'learning_rate' : 1e-4} ,
                'FC_STGNN' : {'train_epochs' : 300 , 'batch_size' : 128 , 'learning_rate' : 5e-3} ,
                'GRU_CM' : {'train_epochs' : 300 , 'batch_size' : 128 , 'learning_rate' : 5e-4} ,
                'HAGCN' : {'train_epochs' : 300 , 'batch_size' : 128 , 'learning_rate' : 5e-4 , 'alpha' : 100} ,
                'HierCorrPool' : {'train_epochs' : 300 , 'batch_size' : 128 , 'learning_rate' : 5e-3} ,
                'LOGO' : {'train_epochs' : 300 , 'batch_size' : 128 , 'learning_rate' : 5e-5 , 'theta' : 0.001} ,
                'ST_Conv' : {'train_epochs' : 300 , 'batch_size' : 128 , 'learning_rate' : 5e-2} ,
                'STAGNN' : {'train_epochs' : 300 , 'batch_size' : 128 , 'learning_rate' : 5e-3} ,
                'STFA' : {'train_epochs' : 300 , 'batch_size' : 128 , 'learning_rate' : 5e-4} ,
                'STGNN' : {'train_epochs' : 300 , 'batch_size' : 128 , 'learning_rate' : 1e-3} ,
                'Dual_Mixer':{'train_epochs' : 300 , 'batch_size' : 128 , 'learning_rate' : 5e-4} ,
                'DLGNet' : {'train_epochs' : 300, 'batch_size' : 128 , 'learning_rate' : 1e-4} ,
                'DLGNet_best' : {'train_epochs' : 300, 'batch_size' : 128 , 'learning_rate' : 5e-5} ,
                'DLGNet_woSHR' : {'train_epochs' : 300, 'batch_size' : 128 , 'learning_rate' : 1e-4} ,
                'DLGNet_woGConv' : {'train_epochs' : 300, 'batch_size' : 128 , 'learning_rate' : 1e-4} ,
            }
            self.alg_hparams = {
                'AGCNN' : {'num_nodes' : 14 ,'input_length' : 20 , 'hidden_dim' : [18, 20] , 'dropout' : 0.2, 'm':15, 'bidirectional': True, 'fcn_hidden_dim':[20,10]},
                'ASTGCNN' : {'num_nodes' : 14 , 'input_length' : 50 , 'encoder_out_dim' : 50 , 'output_dim' : 64 , 'K' : 3, 'hidden_dim' :64} ,
                'CDSG' : {'num_nodes' : 14 ,'input_length' : 50 , 'hidden_dim' : 32 , 'dropout' : 0.1, 'patch_size':5, },
                'DVGTformer' : {'num_nodes' : 14 , 'input_length' : 50 , 'hidden_dim' : [144 , 248] , 'num_heads' : 4 , 'lambda_param' : 0.5 , 'd_ff' : [72 , 124] ,
                                'dropout' : 0.1 , 'num_blocks' : 3} ,
                'FC_STGNN' : {'patch_size' : 1 , 'num_patch' : 50 , 'encoder_time_out' : 3 , 'encoder_hidden_dim' : 8 , 'encoder_out_dim' : 12 , 'encoder_conv_kernel' : 2 ,
                              'hidden_dim' : 8 , 'num_sequential' : 10 , 'num_node' : 14 , 'num_windows' : 74} ,
                'GRU_CM' : {'num_nodes' : 14 , 'input_length' : 50 , 'hidden_dim' : 64} ,
                'HAGCN' : {'patch_size' : 25 , 'num_patch' : 2 , 'hidden_dim' : 64 , 'encoder_hidden_dim' : 60 , 'output_dim' : 32} ,
                'HierCorrPool' : {'patch_size' : 10 , 'num_patch' : 5 , 'input_dim' : 10 , 'hidden_dim' : 10 , 'embedding_dim' : 10 , 'num_nodes' : 14 ,
                                  'encoder_conv_kernel' : 12 , 'num_nodes_out' : 6} ,
                'LOGO' : {'patch_size' : 2 , 'num_patch' : 25 , 'num_nodes' : 14 , 'hidden_dim' : 6} ,
                'ST_Conv' : {'num_nodes' : 14 , 'input_length' : 50 , 'kernel_size' : 7, 'hidden_dim' :50} ,
                'STAGNN' : {'num_nodes' : 14 , 'input_length' : 50 , 'hidden_dim' : 16 , 'output_dim' : 10 , 'num_heads' : 3 , 'threshold' : 0} ,
                'STFA' : {'patch_size' : 2 , 'num_patch' : 25 , 'num_nodes' : 14 , 'hidden_dim' : 16 , 'output_dim' : 5 , 'encoder_hidden_dim' : 64 ,
                          'num_heads' : 10 , 'dropout' : 0.2} ,
                'STGNN' : {'patch_size' : 50 , 'num_patch' : 1 , 'num_nodes' : 14 , 'hidden_dim' : 64 , 'K' : 3 , 'top_k' : 10} ,
                'Dual_Mixer':{'num_nodes' : 14 , 'input_length' : 30 , 'hidden_dim' : 32 , 'dropout' : 0.1},
                'DLGNet' : {'num_nodes' : 14 , 'input_length' : 50 , 'LCE_dim' : 8 , 'z_dim':1, 'hidden_dim' : 32 , 'dropout' : 0.1},
                'DLGNet_best' : {'num_nodes' : 14 ,'input_length' : 50 , 'LCE_dim' : 8 , 'z_dim':2 , 'hidden_dim' : 32 , 'dropout' : 0.1}


            }
        elif dataset_id == 'FD003' :
            self.train_params = {
                'AGCNN' : {'train_epochs' : 300 , 'batch_size' : 128 , 'learning_rate' : 5e-3} ,
                'ASTGCNN' : {'train_epochs' : 300 , 'batch_size' : 128 , 'learning_rate' : 5e-3} ,
                'CDSG' : {'train_epochs' : 300 , 'batch_size' : 128 , 'learning_rate' : 1e-4} ,
                'DVGTformer' : {'train_epochs' : 300 , 'batch_size' : 128 , 'learning_rate' : 1e-4} ,
                'FC_STGNN' : {'train_epochs' : 300 , 'batch_size' : 128 , 'learning_rate' : 1e-3} ,
                'GRU_CM' : {'train_epochs' : 300 , 'batch_size' : 128 , 'learning_rate' : 5e-4} ,
                'HAGCN' : {'train_epochs' : 300 , 'batch_size' : 128 , 'learning_rate' : 5e-3 , 'alpha' : 100} ,
                'HierCorrPool' : {'train_epochs' : 300 , 'batch_size' : 128 , 'learning_rate' : 5e-2} ,
                'LOGO' : {'train_epochs' : 300 , 'batch_size' : 128 , 'learning_rate' : 5e-3 , 'theta' : 0.001} ,
                'ST_Conv' : {'train_epochs' : 300 , 'batch_size' : 128 , 'learning_rate' : 5e-5} ,
                'STAGNN' : {'train_epochs' : 300 , 'batch_size' : 128 , 'learning_rate' : 5e-3} ,
                'STFA' : {'train_epochs' : 300 , 'batch_size' : 128 , 'learning_rate' : 1e-2} ,
                'STGNN' : {'train_epochs' : 300 , 'batch_size' : 128 , 'learning_rate' : 5e-5} ,
                'Dual_Mixer':{'train_epochs' : 300 , 'batch_size' : 128 , 'learning_rate' : 5e-4} ,
                'DLGNet' : {'train_epochs' : 300, 'batch_size' : 128 , 'learning_rate' : 1e-4} , #5e-4
                'DLGNet_best' : {'train_epochs' : 300, 'batch_size' : 128 , 'learning_rate' : 5e-4}

            }
            self.alg_hparams = {
                'AGCNN' : {'num_nodes' : 14 ,'input_length' : 30 , 'hidden_dim' : [18, 20] , 'dropout' : 0.2, 'm':15, 'bidirectional': True, 'fcn_hidden_dim':[20,10]},
                'ASTGCNN' : {'num_nodes' : 14 , 'input_length' : 50 , 'encoder_out_dim' : 50 , 'output_dim' : 64 , 'K' : 3, 'hidden_dim' :64} ,
                'CDSG' : {'num_nodes' : 14 ,'input_length' : 50 , 'hidden_dim' : 32 , 'dropout' : 0.1, 'patch_size':5, },
                'DVGTformer' : {'num_nodes' : 14 , 'input_length' : 50 , 'hidden_dim' : [144 , 248] , 'num_heads' : 4 ,
                                'lambda_param' : 0.5 , 'd_ff' : [72 , 124] , 'dropout' : 0.1 , 'num_blocks' : 3} ,
                'FC_STGNN' : {'patch_size' : 1 , 'num_patch' : 50 , 'encoder_time_out' : 3 , 'encoder_hidden_dim' : 8 , 'encoder_out_dim' : 6 , 'encoder_conv_kernel' : 2 ,
                              'hidden_dim' : 24 , 'num_sequential' : 25 , 'num_node' : 14 , 'num_windows' : 74} ,
                'GRU_CM' : {'num_nodes' : 14 , 'input_length' : 50 , 'hidden_dim' : 64} ,
                'HAGCN' : {'patch_size' : 25 , 'num_patch' : 2 , 'hidden_dim' : 64 , 'encoder_hidden_dim' : 60 ,'output_dim' : 32} ,
                'HierCorrPool' : {'patch_size' : 5 , 'num_patch' : 10 , 'input_dim' : 10 , 'hidden_dim' : 10 , 'embedding_dim' : 10 , 'num_nodes' : 14 ,
                                  'encoder_conv_kernel' : 12 , 'num_nodes_out' : 6} ,
                'LOGO' : {'patch_size' : 10 , 'num_patch' : 5 , 'num_nodes' : 14 , 'hidden_dim' : 32} ,
                'ST_Conv' : {'num_nodes' : 14 , 'input_length' : 50 , 'kernel_size' : 7, 'hidden_dim' :50} ,
                'STAGNN' : {'num_nodes' : 14 , 'input_length' : 50 , 'hidden_dim' : 32 , 'output_dim' : 10 ,'num_heads' : 3 , 'threshold' : 0} ,
                'STFA' : {'patch_size' : 2 , 'num_patch' : 25 , 'num_nodes' : 14 , 'hidden_dim' : 16 , 'output_dim' : 5 , 'encoder_hidden_dim' : 64 , 'num_heads' : 10 ,'dropout' : 0.2} ,
                'STGNN' : {'patch_size' : 50 , 'num_patch' : 1 , 'num_nodes' : 14 , 'hidden_dim' : 64 , 'K' : 3 ,'top_k' : 10} ,
                'Dual_Mixer':{'num_nodes' : 14 , 'input_length' : 30 , 'hidden_dim' : 32 , 'dropout' : 0.1},
                'DLGNet' : {'num_nodes' : 14 ,'input_length' : 50 , 'LCE_dim' : 8 , 'z_dim':1, 'hidden_dim' : 32, 'dropout' : 0.1},
                'DLGNet_best' : {'num_nodes' : 14 ,'input_length' : 50 , 'LCE_dim' : 8 , 'z_dim':4, 'hidden_dim' : 32, 'dropout' : 0.1}

            }
        elif dataset_id == 'FD004' :
            self.train_params = {
                'AGCNN' : {'train_epochs' : 300 , 'batch_size' : 128 , 'learning_rate' : 5e-4} ,
                'ASTGCNN' : {'train_epochs' : 300 , 'batch_size' : 128 , 'learning_rate' : 5e-2} ,
                'CDSG' : {'train_epochs' : 300 , 'batch_size' : 128 , 'learning_rate' : 1e-4} ,
                'DVGTformer' : {'train_epochs' : 300 , 'batch_size' : 128 , 'learning_rate' : 1e-3} ,
                'FC_STGNN' : {'train_epochs' : 300 , 'batch_size' : 128 , 'learning_rate' : 1e-3} ,
                'GRU_CM' : {'train_epochs' : 300 , 'batch_size' : 128 , 'learning_rate' : 5e-3} ,
                'HAGCN' : {'train_epochs' : 300 , 'batch_size' : 128 , 'learning_rate' : 5e-4 , 'alpha' : 100} ,
                'HierCorrPool' : {'train_epochs' : 300 , 'batch_size' : 128 , 'learning_rate' : 1e-4} ,
                'LOGO' : {'train_epochs' : 300 , 'batch_size' : 128 , 'learning_rate' : 1e-4 , 'theta' : 0.001} ,
                'ST_Conv' : {'train_epochs' : 300 , 'batch_size' : 128 , 'learning_rate' : 5e-4} ,
                'STAGNN' : {'train_epochs' : 300 , 'batch_size' : 128 , 'learning_rate' : 5e-2} ,
                'STFA' : {'train_epochs' : 300 , 'batch_size' : 128 , 'learning_rate' : 1e-3} ,
                'STGNN' : {'train_epochs' : 300 , 'batch_size' : 128 , 'learning_rate' : 1e-4} ,
                'Dual_Mixer':{'train_epochs' : 300 , 'batch_size' : 128 , 'learning_rate' : 5e-4} ,
                'DLGNet' : {'train_epochs' : 300 , 'batch_size' : 128 , 'learning_rate' : 5e-4},
                'DLGNet_best' : {'train_epochs' : 300 , 'batch_size' : 128 , 'learning_rate' : 1e-4}

            }
            self.alg_hparams = {
                'AGCNN' : {'num_nodes' : 14 ,'input_length' : 18 , 'hidden_dim' : [18, 20] , 'dropout' : 0.2, 'm':15, 'bidirectional': True, 'fcn_hidden_dim':[20,10]},
                'ASTGCNN' : {'num_nodes' : 14 , 'input_length' : 50 , 'encoder_out_dim' : 50 , 'output_dim' : 64 , 'K' : 3, 'hidden_dim' :64} ,
                'CDSG' : {'num_nodes' : 14 ,'input_length' : 50 , 'hidden_dim' : 32 , 'dropout' : 0.1, 'patch_size':5, },
                'DVGTformer' : {'num_nodes' : 14 , 'input_length' : 50 , 'hidden_dim' : [144 , 248] , 'num_heads' : 4 , 'lambda_param' : 0.5 , 'd_ff' : [72 , 124] ,
                                'dropout' : 0.1 , 'num_blocks' : 3} ,
                'FC_STGNN' : {'patch_size' : 2 , 'num_patch' : 25 , 'encoder_time_out' : 4 , 'encoder_hidden_dim' : 8 , 'encoder_out_dim' : 6 , 'encoder_conv_kernel' : 2 ,
                              'hidden_dim' : 8 , 'num_sequential' : 10 , 'num_node' : 14 , 'num_windows' : 36} ,
                'GRU_CM' : {'num_nodes' : 14 , 'input_length' : 50 , 'hidden_dim' : 64} ,
                'HAGCN' : {'patch_size' : 25 , 'num_patch' : 2 , 'hidden_dim' : 64 , 'encoder_hidden_dim' : 60 , 'output_dim' : 32} ,
                'HierCorrPool' : {'patch_size' : 10 , 'num_patch' : 5 , 'input_dim' : 10 , 'hidden_dim' : 10 , 'embedding_dim' : 10 , 'num_nodes' : 14 ,
                                  'encoder_conv_kernel' : 12 , 'num_nodes_out' : 6} ,
                'LOGO' : {'patch_size' : 10 , 'num_patch' : 5 , 'num_nodes' : 14 , 'hidden_dim' : 10} ,
                'ST_Conv' : {'num_nodes' : 14 , 'input_length' : 50 , 'kernel_size' : 7, 'hidden_dim' :50} ,
                'STAGNN' : {'num_nodes' : 14 , 'input_length' : 50 , 'hidden_dim' : 32 , 'output_dim' : 10 , 'num_heads' : 3 , 'threshold' : 0} ,
                'STFA' : {'patch_size' : 2 , 'num_patch' : 25 , 'num_nodes' : 14 , 'hidden_dim' : 16 , 'output_dim' : 5 , 'encoder_hidden_dim' : 64 ,
                          'num_heads' : 10 , 'dropout' : 0.2} ,
                'STGNN' : {'patch_size' : 25 , 'num_patch' : 2 , 'num_nodes' : 14 , 'hidden_dim' : 64 , 'K' : 5 , 'top_k' : 10} ,
                'Dual_Mixer':{'num_nodes' : 14 , 'input_length' : 30 , 'hidden_dim' : 32 , 'dropout' : 0.1},
                'DLGNet' : {'num_nodes' : 14 ,'input_length' : 50 , 'LCE_dim' : 8 , 'z_dim':1, 'hidden_dim' : 32, 'dropout' : 0.1},
                'DLGNet_best' : {'num_nodes' : 14 ,'input_length' : 50 , 'LCE_dim' : 2 , 'z_dim':1,  'hidden_dim' : 32, 'dropout' : 0.1}
            }
        else :
            raise ValueError ( 'No input dataset id for CMAPSS' )


class N_CMAPSS ( ) :
    def __init__(self , dataset_id=None) :
        super ( N_CMAPSS , self ).__init__ ( )
        if dataset_id in ['DS01', 'DS02', 'DS03', 'DS04', 'DS05', 'DS06', 'DS07']:
            self.train_params = {
                'AGCNN' : {'train_epochs' : 300 , 'batch_size' : 128 } ,
                'ASTGCNN' : {'train_epochs' : 300 , 'batch_size' : 128 } ,
                'CDSG' : {'train_epochs' : 300 , 'batch_size' : 128 } ,
                'DVGTformer' : {'train_epochs' : 300 , 'batch_size' : 128 } ,
                'FC_STGNN' : {'train_epochs' : 300 , 'batch_size' : 128 } ,
                'GRU_CM' : {'train_epochs' : 300 , 'batch_size' : 128 } ,
                'HAGCN' : {'train_epochs' : 300 , 'batch_size' : 128, 'alpha' : 100} ,
                'HierCorrPool' : {'train_epochs' : 300 , 'batch_size' : 128 } ,
                'LOGO' : {'train_epochs' : 300 , 'batch_size' : 128, 'theta' : 0.001} ,
                'ST_Conv' : {'train_epochs' : 300 , 'batch_size' : 128} ,
                'STAGNN' : {'train_epochs' : 300 , 'batch_size' : 128} ,
                'STFA' : {'train_epochs' : 300 , 'batch_size' : 128} ,
                'STGNN' : {'train_epochs' : 300 , 'batch_size' : 128} ,
                'Dual_Mixer' : {'train_epochs' : 300 , 'batch_size' : 128} ,
                'DLGNet' : {'train_epochs' : 300 , 'batch_size' : 128},
            }

            self.alg_hparams = {
                'AGCNN' : {'num_nodes' : 20 ,'input_length' : 18 , 'hidden_dim' : [18, 20] , 'dropout' : 0.2, 'm':15, 'bidirectional': True, 'fcn_hidden_dim':[20,10]},
                'ASTGCNN' : {'num_nodes' : 20 , 'input_length' : 50 , 'encoder_out_dim' : 50 , 'output_dim' : 64 , 'K' : 3, 'hidden_dim' :64} ,
                'CDSG' : {'num_nodes' : 20 ,'input_length' : 50 , 'hidden_dim' : 32 , 'dropout' : 0.1, 'patch_size':5, },
                'DVGTformer' : {'num_nodes' : 20 , 'input_length' : 50 , 'hidden_dim' : [144 , 248] , 'num_heads' : 4 , 'lambda_param' : 0.5 , 'd_ff' : [72 , 124] ,
                                    'dropout' : 0.1 , 'num_blocks' : 3} ,
                'FC_STGNN' : {'patch_size' : 2 , 'num_patch' : 25 , 'encoder_time_out' : 4 , 'encoder_hidden_dim' : 8 , 'encoder_out_dim' : 6 , 'encoder_conv_kernel' : 2 ,
                                  'hidden_dim' : 8 , 'num_sequential' : 10 , 'num_node' : 20 , 'num_windows' : 36} ,
                'GRU_CM' : {'num_nodes' : 20 , 'input_length' : 50 , 'hidden_dim' : 64} ,
                'HAGCN' : {'patch_size' : 25 , 'num_patch' : 2 , 'hidden_dim' : 64 , 'encoder_hidden_dim' : 60 , 'output_dim' : 32} ,
                'HierCorrPool' : {'patch_size' : 10 , 'num_patch' : 5 , 'input_dim' : 10 , 'hidden_dim' : 10 , 'embedding_dim' : 10 , 'num_nodes' : 20 ,
                                      'encoder_conv_kernel' : 12 , 'num_nodes_out' : 16} ,
                'LOGO' : {'input_length' : 50 ,'patch_size' : 10 , 'num_patch' : 5 , 'num_nodes' : 20 , 'hidden_dim' : 16} ,
                'ST_Conv' : {'num_nodes' : 20 , 'input_length' : 50 , 'kernel_size' : 7, 'hidden_dim' :50} ,
                'STAGNN' : {'num_nodes' : 20 , 'input_length' : 50 , 'hidden_dim' : 32 , 'output_dim' : 10 , 'num_heads' : 3 , 'threshold' : 0} ,
                'STFA' : {'patch_size' : 2 , 'num_patch' : 25 , 'num_nodes' : 20 , 'hidden_dim' : 16 , 'output_dim' : 5 , 'encoder_hidden_dim' : 64 ,
                              'num_heads' : 10 , 'dropout' : 0.2} ,
                'STGNN' : {'patch_size' : 50 , 'num_patch' : 1 , 'num_nodes' : 20 , 'hidden_dim' : 64 , 'K' : 3 , 'top_k' : 10} ,
                'Dual_Mixer':{'num_nodes' : 20 , 'input_length' : 30 , 'hidden_dim' : 32 , 'dropout' : 0.1},
                'DLGNet' : {'num_nodes' : 20 ,'input_length' : 50 , 'LCE_dim' : 8 , 'z_dim':1, 'hidden_dim' : 32, 'dropout' : 0.1}
            }
