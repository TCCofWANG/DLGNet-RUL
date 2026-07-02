import warnings
import argparse
from configs.hparams import get_configs
from configs.data_model_configs import update_namespace
from Experiment.Experiment import Exp
warnings.filterwarnings ( "ignore" )

def str2bool(v) :
    if isinstance ( v , bool ) :
        return v
    if v == 'True' :
        return True
    if v == 'False' :
        return False

def add_cmapss_args(parser) :
    parser.add_argument ( '--data_path_CMAPSS' , default = "D:/Datasets/CMAPSS" , type = str ,help = 'data path for CMAPSS ./CMAPSS or D:/Datasets/CMAPSS' )
    parser.add_argument ( '--Data_id_CMAPSS' , default = "FD001" , type = str , help = 'CMAPSS subset for train' )
    parser.add_argument ( '--Data_id_CMAPSS_test' , default = "FD001" , type = str , help = 'CMAPSS for test' )
    parser.add_argument ( '--MAXLIFE_CMAPSS' , default = 125 , type = int , help = 'maxlife for cmapss' )
    parser.add_argument ( '--normalization_CMAPSS' , default = "minmax" , type = str , help = 'way for norm' )
    return parser


def add_ncmapss_args(parser) :
    parser.add_argument ( '--Data_id_N_CMAPSS' , default = "DS01" , type = str , help = 'for N_CMAPSS' )
    parser.add_argument ( '--s' , type = int , default = 10 , help = 'stride of window' )
    parser.add_argument ( '--sampling' , type = int , default = 10 , help = 'sub sampling of the given data. If it is '
                                                                            '10, then this indicates that we assumes '
                                                                            '0.1Hz of data collection' )
    parser.add_argument ( '--change_len' , type = str2bool , default = True , help = 're-generate data when you change input_len' )
    parser.add_argument ( '--rate' , type = float , default = 0.8 , help = 'max_life related' )
    return parser


def add_noise_realted_args(parser) :
    parser.add_argument ( '--noise_level' , default = 0.05 , type = int , help = 'noise level or threshold' )
    parser.add_argument ( '--noise_level_train' , default = 0.05 , type = int , help = 'noise level or threshold' )
    parser.add_argument ( '--noise_level_test' , default = 0.1 , type = int , help = 'noise level or threshold' )


if __name__ == '__main__' :

    parser = argparse.ArgumentParser ( description = __doc__ )
    parser.add_argument ( '--model_name' , default = 'ST_Conv' , type = str ,
                          help = '[ DLGNet, ASTGCNN ,GRU_CM, HAGCN, HierCorrPool, STFA, STAGNN, LOGO, STGNN, FC_STGNN, ST_Conv, '
                                 ' AGCNN, CDSG, DVGTformer, Dual_Mixer ---- DLGNet_woSHR]' )

    parser.add_argument ( '--info' , default = 'NCMAPSS test' , type = str , help = 'extra information' )
    parser.add_argument ( '--train' , default = True , type = str2bool , help = 'Train or test' )
    parser.add_argument ( '--resume' , default = False , type = str2bool , help = 'load checkpoint or not' )
    parser.add_argument ( '--resume_path' , default = 'exp0' , help = 'if resume is True, it will be useful' )
    parser.add_argument ( '--save_path' , default = None ,
                          help = 'If resume is ture the save_path should be None, it will be add 1 save model per training; otherwise use exp0 wiil be useful' )
    parser.add_argument ( '--save_test' , default = False , type = str2bool ,
                          help = 'Save true and prededition for later usage like fiugre maping ' )
    parser.add_argument ( '--loss_type' , default = 'MSE' , type = str , help = 'Loss type: [MSE, MAE ,QUAN]' )

    # 1. load data parameter - common
    parser.add_argument ( '--dataset_name' , default = 'N_CMAPSS' , type = str , help = '[CMAPSS,N_CMAPSS,XJTU]' )
    parser.add_argument ( '--input_length' , default = 50 , type = int , help = 'input_lenth' )
    parser.add_argument ( '--validation' , default = 0.1 , type = float , help = 'validation' )
    parser.add_argument ( '--learning_rate' , default = 0.001 , type = float , help = 'lr which is need for bash run and update from config' )
    parser.add_argument ( '--seed' , type = int , default = 1 , help = "fix random seed" )

    # noise test
    parser.add_argument ( '--add_noise' , default = False , type = str2bool , help = 'add noise to data' )
    # domain adaptation
    parser.add_argument ( '--DA' , default = False , type = str2bool , help = 'Domain adaptation ' )
    # diff prediction but it is not correct ,so set it False
    parser.add_argument ( '--is_diff' , default = False , type = str2bool )
    parser.add_argument ( '--is_minmax' , default = True , type = str2bool )

    # optimizer
    parser.add_argument ( '--optimizer' , default = 'Adam' , type = str , help = 'optimizer to use' )
    parser.add_argument ( '--learning_rate_patience' , default = 10 , type = int ,
                          help = 'number of epochs with no improvement before reducing learning rate' )
    parser.add_argument ( '--learning_rate_factor' , default = 0.3 , type = float ,
                          help = 'factor to multiply learning rate by' )
    parser.add_argument ( '--early_stop_patience' , default = 15 , type = int ,
                          help = 'number of epochs with no improvement before stopping' )

    temp_args , _ = parser.parse_known_args ( )
    if temp_args.dataset_name == 'CMAPSS' :
        parser = add_cmapss_args ( parser )

    elif temp_args.dataset_name == 'N_CMAPSS' :
        parser = add_ncmapss_args ( parser )
    else :
        raise ValueError ( 'without corresponding dataset' )

    if temp_args.add_noise :
        parser = add_noise_realted_args ( parser )

    args = parser.parse_args ( )

    # get/update model specific configs
    hparams_class = get_configs ( args.dataset_name , args.Data_id_CMAPSS if args.dataset_name == "CMAPSS" else args.Data_id_N_CMAPSS )
    try :
        train_configs = hparams_class.train_params[args.model_name]
        model_configs = hparams_class.alg_hparams[args.model_name]
        update_namespace ( args , train_configs )
        update_namespace ( args , model_configs )
    except Exception as X :
        print ( X )

    print ( f"|{'=' * 101}|" )
    # print all configs
    for key , value in args.__dict__.items ( ) :
        # turn all the config to str
        print ( f"|{str ( key ):>50s}|{str ( value ):<50s}|" )
    print ( f"|{'=' * 101}|" )

    exp = Exp ( args )
    exp.start ( )
