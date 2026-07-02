"""
We take the hyper-parameters either from the original papers or from GNN_RUL_Benchmarking (https://github.com/Frank-Wang-oss/GNN_RUL_Benchmarking).
We experiment with different learning rates from [0.05, 0.01, 0.005, 0.001, 0.0005, 0.0001] and select the best one.
However, it is important to note that the current hyper-parameter values are not necessarily optimal for a specific task, as several other hyper-parameters remain untuned.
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
                'FC_STGNN' : {'train_epochs' : 300, 'batch_size' : 128} ,
                'HierCorrPool' : {'train_epochs' : 300, 'batch_size' : 128 } ,
                'LOGO' : {'train_epochs' : 300, 'batch_size' : 128  , 'theta' : 0.001} ,
                'ASTGCNN' : {'train_epochs' : 300, 'batch_size' : 128 } ,
                'STFA' : {'train_epochs' : 300, 'batch_size' : 128 } ,
                'ST_Conv' : {'train_epochs' : 300, 'batch_size' : 128 } ,
                'HAGCN' : {'train_epochs' : 300, 'batch_size' : 128 , 'alpha' : 100} ,
                'RGCNU' : {'train_epochs' : 300, 'batch_size' : 128  , 'lambda' : 0.1} ,
                'STAGNN' : {'train_epochs' : 300, 'batch_size' : 128 } ,
                'DVGTformer' : {'train_epochs' : 300, 'batch_size' : 128 } ,
                'GRU_CM' : {'train_epochs' : 300, 'batch_size' : 128 } ,
                'STGNN' : {'train_epochs' : 300, 'batch_size' : 128 } ,

                'AGCNN' : {'train_epochs' : 300, 'batch_size' : 128 } ,
                'CDSG' : {'train_epochs' : 300, 'batch_size' : 128 } ,

                'FC_STGNN_SP' : {'train_epochs' : 300, 'batch_size' : 128 } ,

                'DLGNet' : {'train_epochs' : 300 , 'batch_size' : 128 },#1e-4__5e-3
                'DLGNet_best' : {'train_epochs' : 300 , 'batch_size' : 128 },
                'DLGNet_woSHR' : {'train_epochs' : 300 , 'batch_size' : 128 },

                'TCC' : {'train_epochs' : 300, 'batch_size' : 128 }
            }

            self.alg_hparams = {
                'FC_STGNN' : {'patch_size' : 25 , 'num_patch' : 2 , 'encoder_time_out' : 27 , 'encoder_hidden_dim' : 8 , 'encoder_out_dim' : 32 , 'encoder_conv_kernel' : 2 ,
                              'hidden_dim' : 8 , 'num_sequential' : 6 , 'num_node' : 14 , 'num_windows' : 2} ,
                'HierCorrPool' : {'patch_size' : 25 , 'num_patch' : 2 , 'input_dim' : 10 , 'hidden_dim' : 10 , 'embedding_dim' : 10 , 'num_nodes' : 14,
                                  'encoder_conv_kernel' : 8 , 'num_nodes_out' : 6} ,
                'LOGO' : {'patch_size' : 10 , 'num_patch' : 5 , 'num_nodes' : 14 , 'hidden_dim' : 8} ,
                'ASTGCNN' : {'num_nodes' : 14 , 'time_length' : 50 , 'encoder_out_dim' : 50 , 'output_dim' : 64, 'K' : 3, 'hidden_dim' :64} ,
                'STFA' : {'patch_size' : 2 , 'num_patch' : 25 , 'num_nodes' : 14 , 'hidden_dim' : 16 ,'output_dim' : 5 , 'encoder_hidden_dim' : 64 , 'num_heads' : 10 ,
                          'dropout' : 0.2 } ,
                'ST_Conv' : {'num_nodes' : 14 , 'time_length' : 50 , 'kernel_size' : 7, 'hidden_dim' :50} ,
                'HAGCN' : {'patch_size' : 10 , 'num_patch' : 5 , 'hidden_dim' : 64 , 'encoder_hidden_dim' : 60 , 'output_dim' : 32} ,
                'RGCNU' : {'num_nodes' : 14 , 'time_length' : 50 , 'hidden_dim' : 32 , 'encoder_hidden_dim' : 32 , 'kernel_size' : 3 , 'alpha' : 1} ,
                'STAGNN' : {'num_nodes' : 14 , 'time_length' : 50 , 'hidden_dim' : 64 , 'output_dim' : 10 , 'num_heads' : 3 , 'threshold' : 0} ,
                'DVGTformer' : {'num_nodes' : 14 , 'time_length' : 50 , 'hidden_dim' : [144 , 248] , 'num_heads' : 4 , 'lambda_param' : 0.5 , 'd_ff' : [72 , 124] ,
                                'dropout' : 0.1 , 'num_blocks' : 3} ,
                'GRU_CM' : {'num_nodes' : 14 , 'time_length' : 50 , 'gru_hidden_dim' : 64} ,
                'STGNN' : {'patch_size' : 50 , 'num_patch' : 1 , 'num_nodes' : 14 , 'hidden_dim' : 64 , 'K' : 3 , 'top_k' : 10} ,

                'AGCNN' : {'num_nodes' : 14 ,'input_length' : 30 , 'hidden_dim' : [18, 20] , 'dropout' : 0.2, 'm':15, 'bidirectional': True, 'fcn_hidden_dim':[20,10]},
                'CDSG' : {'num_nodes' : 14 ,'input_length' : 50 , 'hidden_dim' : 32 , 'dropout' : 0.1, 'patch_size':5, },

                'DLGNet' : {'num_nodes' : 14 ,'input_length' : 50 , 'LCE_dim' : 8 , 'z_dim':1 , 'hidden_dim' : 32 , 'dropout' : 0.1},
                'DLGNet_best' : {'num_nodes' : 14 ,'input_length' : 50 , 'LCE_dim' : 8 , 'z_dim':1 , 'hidden_dim' : 48 , 'dropout' : 0.1},
                'DLGNet_woSHR' : {'num_nodes' : 14 ,'input_length' : 50 , 'LCE_dim' : 10 , 'hidden_dim' : 32 , 'dropout' : 0.1},
                'TCC' : {'num_nodes' : 14 ,'input_length' : 50 , 'LCE_dim' : 10 , 'hidden_dim' : 32 , 'dropout' : 0.1},
            }

        elif dataset_id == 'FD002' :
            self.train_params = {
                'FC_STGNN' : {'train_epochs' : 300, 'batch_size' : 128 } ,
                'HierCorrPool' : {'train_epochs' : 300, 'batch_size' : 128 } ,
                'LOGO' : {'train_epochs' : 300, 'batch_size' : 128  , 'theta' : 0.01} ,
                'ASTGCNN' : {'train_epochs' : 300, 'batch_size' : 128 } ,
                'STFA' : {'train_epochs' : 300, 'batch_size' : 128 } ,
                'ST_Conv' : {'train_epochs' : 300, 'batch_size' : 128 } ,
                'HAGCN' : {'train_epochs' : 300, 'batch_size' : 128  , 'alpha' : 100} ,
                'RGCNU' : {'train_epochs' : 300, 'batch_size' : 128  , 'lambda' : 0.1} ,
                'STAGNN' : {'train_epochs' : 300, 'batch_size' : 128 } ,
                'DVGTformer' : {'train_epochs' : 300, 'batch_size' : 128 } ,
                'GRU_CM' : {'train_epochs' : 300, 'batch_size' : 128 } ,
                'STGNN' : {'train_epochs' : 300, 'batch_size' : 128 } ,

                'AGCNN' : {'train_epochs' : 300, 'batch_size' : 128 } ,
                'CDSG' : {'train_epochs' : 300, 'batch_size' : 128 } ,

                'DLGNet' : {'train_epochs' : 300, 'batch_size' : 128 } ,
                'DLGNet_best' : {'train_epochs' : 300, 'batch_size' : 128} ,
                'DLGNet_woSHR' : {'train_epochs' : 300, 'batch_size' : 128 } ,

            }
            self.alg_hparams = {
                'FC_STGNN' : {'patch_size' : 1 , 'num_patch' : 50 , 'encoder_time_out' : 3 , 'encoder_hidden_dim' : 8 , 'encoder_out_dim' : 12 , 'encoder_conv_kernel' : 2 ,
                              'hidden_dim' : 8 , 'num_sequential' : 10 , 'num_node' : 14 , 'num_windows' : 74} ,
                'HierCorrPool' : {'patch_size' : 10 , 'num_patch' : 5 , 'input_dim' : 10 , 'hidden_dim' : 10 , 'embedding_dim' : 10 , 'num_nodes' : 14 ,
                                  'encoder_conv_kernel' : 12 , 'num_nodes_out' : 6} ,
                'LOGO' : {'patch_size' : 2 , 'num_patch' : 25 , 'num_nodes' : 14 , 'hidden_dim' : 6} ,
                'ASTGCNN' : {'num_nodes' : 14 , 'time_length' : 50 , 'encoder_out_dim' : 50 , 'output_dim' : 64 , 'K' : 3, 'hidden_dim' :64} ,
                'STFA' : {'patch_size' : 2 , 'num_patch' : 25 , 'num_nodes' : 14 , 'hidden_dim' : 16 , 'output_dim' : 5 , 'encoder_hidden_dim' : 64 ,
                          'num_heads' : 10 , 'dropout' : 0.2} ,
                'ST_Conv' : {'num_nodes' : 14 , 'time_length' : 50 , 'kernel_size' : 7, 'hidden_dim' :50} ,
                'HAGCN' : {'patch_size' : 25 , 'num_patch' : 2 , 'hidden_dim' : 64 , 'encoder_hidden_dim' : 60 , 'output_dim' : 32} ,
                'RGCNU' : {'num_nodes' : 14 , 'time_length' : 50 , 'hidden_dim' : 32 , 'encoder_hidden_dim' : 32 , 'kernel_size' : 3 , 'alpha' : 1} ,
                'STAGNN' : {'num_nodes' : 14 , 'time_length' : 50 , 'hidden_dim' : 16 , 'output_dim' : 10 , 'num_heads' : 3 , 'threshold' : 0} ,
                'DVGTformer' : {'num_nodes' : 14 , 'time_length' : 50 , 'hidden_dim' : [144 , 248] , 'num_heads' : 4 , 'lambda_param' : 0.5 , 'd_ff' : [72 , 124] , 'dropout' : 0.1 , 'num_blocks' : 3} ,
                'GRU_CM' : {'num_nodes' : 14 , 'time_length' : 50 , 'hidden_dim' : 64} ,
                'STGNN' : {'patch_size' : 50 , 'num_patch' : 1 , 'num_nodes' : 14 , 'hidden_dim' : 64 , 'K' : 3 , 'top_k' : 10} ,

                'AGCNN' : {'num_nodes' : 14 ,'input_length' : 20 , 'hidden_dim' : [18, 20] , 'dropout' : 0.2, 'm':15, 'bidirectional': True, 'fcn_hidden_dim':[20,10]},
                'CDSG' : {'num_nodes' : 14 ,'input_length' : 50 , 'hidden_dim' : 32 , 'dropout' : 0.1, 'patch_size':5, },

                'DLGNet' : {'num_nodes' : 14 , 'input_length' : 50 , 'LCE_dim' : 8 , 'z_dim':1, 'hidden_dim' : 32 , 'dropout' : 0.1},
                'DLGNet_best' : {'num_nodes' : 14 ,'input_length' : 50 , 'LCE_dim' : 8 , 'z_dim':2 , 'hidden_dim' : 32 , 'dropout' : 0.1},
                'DLGNet_woSHR' : {'num_nodes' : 14 , 'input_length' : 50 , 'LCE_dim' : 10 , 'hidden_dim' : 32 , 'dropout' : 0.1}

            }
        elif dataset_id == 'FD003' :
            self.train_params = {
                'FC_STGNN' : {'train_epochs' : 300, 'batch_size' : 128 } ,
                'HierCorrPool' : {'train_epochs' : 300, 'batch_size' : 128 } ,
                'LOGO' : {'train_epochs' : 300, 'batch_size' : 128  , 'theta' : 0.01} ,
                'ASTGCNN' : {'train_epochs' : 300, 'batch_size' : 128 } ,
                'STFA' : {'train_epochs' : 300, 'batch_size' : 128 } ,
                'ST_Conv' : {'train_epochs' : 300, 'batch_size' : 128} ,
                'HAGCN' : {'train_epochs' : 300, 'batch_size' : 128  , 'alpha' : 100} ,
                'RGCNU' : {'train_epochs' : 300, 'batch_size' : 128  , 'lambda' : 0.1} ,
                'STAGNN' : {'train_epochs' : 300, 'batch_size' : 128} ,
                'DVGTformer' : {'train_epochs' : 300, 'batch_size' : 128 } ,
                'GRU_CM' : {'train_epochs' : 300, 'batch_size' : 128 } ,
                'STGNN' : {'train_epochs' : 300, 'batch_size' : 128 } ,

                'AGCNN' : {'train_epochs' : 300, 'batch_size' : 128 } ,
                'CDSG' : {'train_epochs' : 300, 'batch_size' : 128 } ,

                'DLGNet' : {'train_epochs' : 300, 'batch_size' : 128 } , #5e-4
                'DLGNet_best' : {'train_epochs' : 300, 'batch_size' : 128 } ,
                'DLGNet_woSHR' : {'train_epochs' : 300, 'batch_size' : 128 }

            }
            self.alg_hparams = {
                'FC_STGNN' : {'patch_size' : 1 , 'num_patch' : 50 , 'encoder_time_out' : 3 , 'encoder_hidden_dim' : 8 , 'encoder_out_dim' : 6 , 'encoder_conv_kernel' : 2 ,
                              'hidden_dim' : 24 , 'num_sequential' : 25 , 'num_node' : 14 , 'num_windows' : 74} ,
                'HierCorrPool' : {'patch_size' : 5 , 'num_patch' : 10 , 'input_dim' : 10 , 'hidden_dim' : 10 , 'embedding_dim' : 10 , 'num_nodes' : 14 ,
                                  'encoder_conv_kernel' : 12 , 'num_nodes_out' : 6} ,
                'LOGO' : {'patch_size' : 10 , 'num_patch' : 5 , 'num_nodes' : 14 , 'hidden_dim' : 32} ,
                'ASTGCNN' : {'num_nodes' : 14 , 'input_length' : 50 , 'encoder_out_dim' : 50 , 'output_dim' : 64 , 'K' : 3, 'hidden_dim' :64} ,
                'STFA' : {'patch_size' : 2 , 'num_patch' : 25 , 'num_nodes' : 14 , 'hidden_dim' : 16 , 'output_dim' : 5 , 'encoder_hidden_dim' : 64 , 'num_heads' : 10 ,
                          'dropout' : 0.2} ,
                'ST_Conv' : {'num_nodes' : 14 , 'input_length' : 50 , 'kernel_size' : 7, 'hidden_dim' :50} ,
                'HAGCN' : {'patch_size' : 25 , 'num_patch' : 2 , 'hidden_dim' : 64 , 'encoder_hidden_dim' : 60 ,
                           'output_dim' : 32} ,
                'RGCNU' : {'num_nodes' : 14 , 'input_length' : 50 , 'hidden_dim' : 32 , 'encoder_hidden_dim' : 32 ,
                           'kernel_size' : 3 , 'alpha' : 1} ,
                'STAGNN' : {'num_nodes' : 14 , 'input_length' : 50 , 'hidden_dim' : 32 , 'output_dim' : 10 ,
                            'num_heads' : 3 , 'threshold' : 0} ,
                'DVGTformer' : {'num_nodes' : 14 , 'input_length' : 50 , 'hidden_dim' : [144 , 248] , 'num_heads' : 4 ,
                                'lambda_param' : 0.5 , 'd_ff' : [72 , 124] , 'dropout' : 0.1 , 'num_blocks' : 3} ,
                'GRU_CM' : {'num_nodes' : 14 , 'time_length' : 50 , 'hidden_dim' : 64} ,
                'STGNN' : {'patch_size' : 50 , 'num_patch' : 1 , 'num_nodes' : 14 , 'hidden_dim' : 64 , 'K' : 3 ,'top_k' : 10} ,

                'AGCNN' : {'num_nodes' : 14 ,'input_length' : 30 , 'hidden_dim' : [18, 20] , 'dropout' : 0.2, 'm':15, 'bidirectional': True, 'fcn_hidden_dim':[20,10]},
                'CDSG' : {'num_nodes' : 14 ,'input_length' : 50 , 'hidden_dim' : 32 , 'dropout' : 0.1, 'patch_size':5, },

                'DLGNet' : {'num_nodes' : 14 ,'input_length' : 50 , 'LCE_dim' : 8 , 'z_dim':1, 'hidden_dim' : 32, 'dropout' : 0.1},
                'DLGNet_best' : {'num_nodes' : 14 ,'input_length' : 50 , 'LCE_dim' : 8 , 'z_dim':4, 'hidden_dim' : 32, 'dropout' : 0.1},
                'DLGNet_woSHR' : {'num_nodes' : 14 ,'input_length' : 50 , 'LCE_dim' : 10 , 'hidden_dim' : 32, 'dropout' : 0.1}

            }
        elif dataset_id == 'FD004' :
            self.train_params = {
                'FC_STGNN' : {'train_epochs' : 300 , 'batch_size' : 128 } ,
                'HierCorrPool' : {'train_epochs' : 300 , 'batch_size' : 128 } ,
                'LOGO' : {'train_epochs' : 300 , 'batch_size' : 128  , 'theta' : 0.001} ,
                'ASTGCNN' : {'train_epochs' : 300 , 'batch_size' : 128 } ,
                'STFA' : {'train_epochs' : 300 , 'batch_size' : 128 } ,
                'ST_Conv' : {'train_epochs' : 300 , 'batch_size' : 128 } ,
                'HAGCN' : {'train_epochs' : 300 , 'batch_size' : 128  , 'alpha' : 100} ,
                'RGCNU' : {'train_epochs' : 300 , 'batch_size' : 128  , 'lambda' : 0.1} ,
                'STAGNN' : {'train_epochs' : 300 , 'batch_size' : 128 } ,
                'DVGTformer' : {'train_epochs' : 300 , 'batch_size' : 128 } ,
                'GRU_CM' : {'train_epochs' : 300 , 'batch_size' : 128 } ,
                'STGNN' : {'train_epochs' : 300 , 'batch_size' : 128 } ,

                'AGCNN' : {'train_epochs' : 300 , 'batch_size' : 128 } ,
                'CDSG' : {'train_epochs' : 300 , 'batch_size' : 128 } ,

                'DLGNet' : {'train_epochs' : 300 , 'batch_size' : 128 },
                'DLGNet_best' : {'train_epochs' : 300 , 'batch_size' : 128 },
                'DLGNet_woSHR' : {'train_epochs' : 300 , 'batch_size' : 128 } ,

            }
            self.alg_hparams = {
                'FC_STGNN' : {'patch_size' : 2 , 'num_patch' : 25 , 'encoder_time_out' : 4 , 'encoder_hidden_dim' : 8 , 'encoder_out_dim' : 6 , 'encoder_conv_kernel' : 2 ,
                              'hidden_dim' : 8 , 'num_sequential' : 10 , 'num_node' : 14 , 'num_windows' : 36} ,
                'HierCorrPool' : {'patch_size' : 10 , 'num_patch' : 5 , 'input_dim' : 10 , 'hidden_dim' : 10 , 'embedding_dim' : 10 , 'num_nodes' : 14 ,
                                  'encoder_conv_kernel' : 12 , 'num_nodes_out' : 6} ,
                'LOGO' : {'patch_size' : 10 , 'num_patch' : 5 , 'num_nodes' : 14 , 'hidden_dim' : 10} ,
                'ASTGCNN' : {'num_nodes' : 14 , 'time_length' : 50 , 'encoder_out_dim' : 50 , 'output_dim' : 64 , 'K' : 3, 'hidden_dim' :64} ,
                'STFA' : {'patch_size' : 2 , 'num_patch' : 25 , 'num_nodes' : 14 , 'hidden_dim' : 16 , 'output_dim' : 5 , 'encoder_hidden_dim' : 64 ,
                          'num_heads' : 10 , 'dropout' : 0.2} ,
                'ST_Conv' : {'num_nodes' : 14 , 'time_length' : 50 , 'kernel_size' : 7, 'hidden_dim' :50} ,
                'HAGCN' : {'patch_size' : 50 , 'num_patch' : 1 , 'hidden_dim' : 64 , 'encoder_hidden_dim' : 60 , 'output_dim' : 32} ,
                'RGCNU' : {'num_nodes' : 14 , 'time_length' : 50 , 'hidden_dim' : 32 , 'encoder_hidden_dim' : 32 , 'kernel_size' : 3 , 'alpha' : 1} ,
                'STAGNN' : {'num_nodes' : 14 , 'time_length' : 50 , 'hidden_dim' : 32 , 'output_dim' : 10 , 'num_heads' : 3 , 'threshold' : 0} ,
                'DVGTformer' : {'num_nodes' : 14 , 'time_length' : 50 , 'hidden_dim' : [144 , 248] , 'num_heads' : 4 , 'lambda_param' : 0.5 , 'd_ff' : [72 , 124] ,
                                'dropout' : 0.1 , 'num_blocks' : 3} ,
                'GRU_CM' : {'num_nodes' : 14 , 'time_length' : 50 , 'hidden_dim' : 64} ,
                'STGNN' : {'patch_size' : 50 , 'num_patch' : 1 , 'num_nodes' : 14 , 'hidden_dim' : 64 , 'K' : 3 , 'top_k' : 10} ,

                'AGCNN' : {'num_nodes' : 14 ,'input_length' : 18 , 'hidden_dim' : [18, 20] , 'dropout' : 0.2, 'm':15, 'bidirectional': True, 'fcn_hidden_dim':[20,10]},
                'CDSG' : {'num_nodes' : 14 ,'input_length' : 50 , 'hidden_dim' : 32 , 'dropout' : 0.1, 'patch_size':5, },

                'DLGNet' : {'num_nodes' : 14 ,'input_length' : 50 , 'LCE_dim' : 8 , 'z_dim':1, 'hidden_dim' : 32, 'dropout' : 0.1},
                'DLGNet_best' : {'num_nodes' : 14 ,'input_length' : 50 , 'LCE_dim' : 2 , 'z_dim':1,  'hidden_dim' : 32, 'dropout' : 0.1},
                'DLGNet_woSHR' : {'num_nodes' : 14 ,'input_length' : 50 , 'LCE_dim' : 10 , 'hidden_dim' : 32, 'dropout' : 0.1}

            }
        else :
            raise ValueError ( 'No input dataset id for CMAPSS' )


class N_CMAPSS ( ) :
    def __init__(self , dataset_id=None) :
        super ( N_CMAPSS , self ).__init__ ( )
        if dataset_id in ['DS01', 'DS02', 'DS03', 'DS04', 'DS05', 'DS06', 'DS07']:
            self.train_params = {
                'FC_STGNN' : {'train_epochs' : 300, 'batch_size' : 128 } ,
                    'HierCorrPool' : {'train_epochs' : 300, 'batch_size' : 128 } ,
                    'LOGO' : {'train_epochs' : 300, 'batch_size' : 128  , 'theta' : 0.001} ,
                    'ASTGCNN' : {'train_epochs' : 300, 'batch_size' : 128 } ,
                    'STFA' : {'train_epochs' : 300, 'batch_size' : 128 } ,
                    'ST_Conv' : {'train_epochs' : 300, 'batch_size' : 128 } ,
                    'HAGCN' : {'train_epochs' : 300, 'batch_size' : 128  , 'alpha' : 100} ,
                    'RGCNU' : {'train_epochs' : 300, 'batch_size' : 128  , 'lambda' : 0.1} ,
                    'STAGNN' : {'train_epochs' : 300, 'batch_size' : 128 } ,
                    'DVGTformer' : {'train_epochs' : 300, 'batch_size' : 128 } ,
                    'GRU_CM' : {'train_epochs' : 300, 'batch_size' : 128 } ,
                    'STGNN' : {'train_epochs' : 300, 'batch_size' : 128 } ,

                    'AGCNN' : {'train_epochs' : 300, 'batch_size' : 128 } ,
                    'CDSG' : {'train_epochs' : 300, 'batch_size' : 128 } ,

                    'DLGNet' : {'train_epochs' : 300, 'batch_size' : 128 },
                    'DLGNet_woSHR' : {'train_epochs' : 300, 'batch_size' : 128 } ,

            }

            self.alg_hparams = {
                'FC_STGNN' : {'patch_size' : 2 , 'num_patch' : 25 , 'encoder_time_out' : 4 , 'encoder_hidden_dim' : 8 , 'encoder_out_dim' : 6 , 'encoder_conv_kernel' : 2 ,
                                  'hidden_dim' : 8 , 'num_sequential' : 10 , 'num_node' : 14 , 'num_windows' : 36} ,
                    'HierCorrPool' : {'patch_size' : 10 , 'num_patch' : 5 , 'input_dim' : 10 , 'hidden_dim' : 10 , 'embedding_dim' : 10 , 'num_nodes' : 14 ,
                                      'encoder_conv_kernel' : 12 , 'num_nodes_out' : 6} ,
                    'LOGO' : {'patch_size' : 10 , 'num_patch' : 5 , 'num_nodes' : 14 , 'hidden_dim' : 10} ,
                    'ASTGCNN' : {'num_nodes' : 14 , 'time_length' : 50 , 'encoder_out_dim' : 50 , 'output_dim' : 64 , 'K' : 3, 'hidden_dim' :64} ,
                    'STFA' : {'patch_size' : 2 , 'num_patch' : 25 , 'num_nodes' : 14 , 'hidden_dim' : 16 , 'output_dim' : 5 , 'encoder_hidden_dim' : 64 ,
                              'num_heads' : 10 , 'dropout' : 0.2} ,
                    'ST_Conv' : {'num_nodes' : 14 , 'time_length' : 50 , 'kernel_size' : 7, 'hidden_dim' :50} ,
                    'HAGCN' : {'patch_size' : 50 , 'num_patch' : 1 , 'hidden_dim' : 64 , 'encoder_hidden_dim' : 60 , 'output_dim' : 32} ,
                    'RGCNU' : {'num_nodes' : 14 , 'time_length' : 50 , 'hidden_dim' : 32 , 'encoder_hidden_dim' : 32 , 'kernel_size' : 3 , 'alpha' : 1} ,
                    'STAGNN' : {'num_nodes' : 14 , 'time_length' : 50 , 'hidden_dim' : 32 , 'output_dim' : 10 , 'num_heads' : 3 , 'threshold' : 0} ,
                    'DVGTformer' : {'num_nodes' : 14 , 'time_length' : 50 , 'hidden_dim' : [144 , 248] , 'num_heads' : 4 , 'lambda_param' : 0.5 , 'd_ff' : [72 , 124] ,
                                    'dropout' : 0.1 , 'num_blocks' : 3} ,
                    'GRU_CM' : {'num_nodes' : 14 , 'time_length' : 50 , 'hidden_dim' : 64} ,
                    'STGNN' : {'patch_size' : 50 , 'num_patch' : 1 , 'num_nodes' : 14 , 'hidden_dim' : 64 , 'K' : 3 , 'top_k' : 10} ,

                    'AGCNN' : {'num_nodes' : 14 ,'input_length' : 18 , 'hidden_dim' : [18, 20] , 'dropout' : 0.2, 'm':15, 'bidirectional': True, 'fcn_hidden_dim':[20,10]},
                    'CDSG' : {'num_nodes' : 14 ,'input_length' : 50 , 'hidden_dim' : 32 , 'dropout' : 0.1, 'patch_size':5, },

                    'DLGNet' : {'num_nodes' : 14 ,'input_length' : 50 , 'LCE_dim' : 10 , 'hidden_dim' : 32, 'dropout' : 0.1},
                    'DLGNet_woSHR' : {'num_nodes' : 14 ,'input_length' : 50 , 'LCE_dim' : 10 , 'hidden_dim' : 32, 'dropout' : 0.1}
            }
