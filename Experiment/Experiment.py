import random
import sys
sys.path.append ( ".." )
import os
import numpy as np
import shutil
import torch
from torch import optim
import torch.nn as nn
from time import time
import matplotlib.pyplot as plt
from sklearn.metrics import mean_squared_error
import yaml
from N_CMAPSS_Related.N_CMAPSS_load_data import get_n_cmapss_data_, N_CMAPSSData
from CMAPSS_Related.load_data_CMAPSS import get_cmapss_data_
from CMAPSS_Related.CMAPSS_Dataset import CMAPSSData

# from XJTU_Related.load_data_XJTU import get_xjtu_data_
# from XJTU_Related.XJTU_Dataset import XJTUData
from torch.utils.data import DataLoader

from Models import *

from Experiment.Early_Stopping import EarlyStopping
from Experiment.learining_rate_adjust import adjust_learning_rate_class
from Experiment.HTS_Loss_Function import Weighted_MSE_Loss, MSE_Smoothness_Loss

from tool.Write_csv import *
import datetime
import torch.nn.functional as F

from tqdm import tqdm

"""
This file only used for CMAPSS Datase
"""


class Exp ( object ) :
    def __init__(self, args) :
        self.args = args
        self.device = self._acquire_device ()

        self._get_path()

        # load CMAPSS dataset
        self.train_data, self.train_loader, self.vali_data, self.vali_loader, self.test_data, self.test_loader, self.input_feature = self._get_data ()

        # build the Inception-Attention Model:
        self.model = self._get_model()

        # What optimisers and loss functions can be used by the model
        self.optimizer_dict = {"Adam" : optim.Adam, "AdamW" : optim.AdamW}
        self.criterion_dict = {"MSE" : nn.MSELoss, "CrossEntropy" : nn.CrossEntropyLoss,
                               "WeightMSE" : Weighted_MSE_Loss, "smooth_mse" : MSE_Smoothness_Loss}

    # choose device
    def _acquire_device(self) :
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        if torch.cuda.is_available():
            print(f'Using GPU: {torch.cuda.get_device_name(0)}')
            print(f'CUDA_VISIBLE_DEVICES = {os.environ.get("CUDA_VISIBLE_DEVICES", "Not set (using default GPU 0)")}')
        else :
            print ( 'Use CPU' )
        return device

    # ------------------- function to build model -------------------------------------
    # , , , , , , , ,  --,
    def _get_model(self) :
        if self.args.model_name == 'ASTGCNN' :
            model = ASTGCNN_model ( self.args )
        elif self.args.model_name == 'GRU_CM' :
            model = GRU_CM_model ( self.args )
        elif self.args.model_name == 'HAGCN' :
            model = HAGCN_model ( self.args)
        elif self.args.model_name == 'HierCorrPool':
            model = HierCorrPool_model(self.args)
        elif self.args.model_name == 'STFA' :
            model = STFA_model ( self.args)
        elif self.args.model_name == 'LOGO':
            model = LOGO_model ( self.args)
        elif self.args.model_name == 'DVGTformer':
            model = DVGTformer_model ( self.args)
        elif self.args.model_name == 'STGNN':
            model = STGNN_model ( self.args)
        elif self.args.model_name == 'FC_STGNN':
            model = FC_STGNN_RUL_model(self.args)
        elif self.args.model_name == 'ST_Conv':
            model = ST_Conv_model(self.args)
        elif self.args.model_name == 'STAGNN':
            model = STAGNN_model(self.args)
        elif self.args.model_name == 'AGCNN':
            model = AGCNN_model(self.args)
        elif self.args.model_name == 'CDSG':
            model = CDSG_model(self.args)
        elif self.args.model_name == 'DualMixer' or self.args.model_name == 'Dual_Mixer':
            model = DualMLPMixer(self.args)
        elif self.args.model_name == 'FC_STGNN' or self.args.model_name == 'FCSTGNN':
            model = FC_STGNN_RUL_model(self.args)

        elif 'DLGNet' == self.args.model_name or 'DLGNet_best' == self.args.model_name:
            model = DLGNet ( self.args )


        self.trainable_parameters= np.sum ( [para.numel () for para in model.parameters ()] )
        print ( "Parameter :",  self.trainable_parameters)

        return model.to ( self.device )

    # --------------------------- select optimizer ------------------------------
    def _select_optimizer(self) :
        if self.args.optimizer not in self.optimizer_dict.keys () :
            raise NotImplementedError

        model_optim = self.optimizer_dict[self.args.optimizer] ( self.model.parameters (),
                                                                 lr = self.args.learning_rate )
        self.grad_clip = 1.0
        return model_optim

    # ---------------------------- select criterion --------------------------------
    def _select_criterion(self) :
        if self.args.criterion not in self.criterion_dict.keys () :
            raise NotImplementedError

        criterion = self.criterion_dict[self.args.criterion] ()
        return criterion

    # ------------------------ get Dataloader -------------------------------------

    #  funnction of load CMPASS Dataset
    def _get_data(self) :
        args = self.args
        # train and validation dataset
        if self.args.dataset_name == 'CMAPSS' :
            X_train, y_train, index_train, X_vali, y_vali, index_vali, X_test, y_test, index_test, self.global_input = get_cmapss_data_ (
                data_path = args.data_path_CMAPSS, Data_id = args.Data_id_CMAPSS, test_Data_id =args.Data_id_CMAPSS_test, sequence_length = args.input_length,
                MAXLIFE = args.MAXLIFE_CMAPSS, is_difference = args.is_diff, validation = args.validation )
            self.max_life = args.MAXLIFE_CMAPSS

        elif self.args.dataset_name == 'N_CMAPSS' :
            # X_train, I_train, y_train, X_vali, I_vali, y_vali, X_test_valid_data, Y_test_valid_label, max_life.tolist()
            X_train, index_train, y_train, X_vali, index_vali, y_vali, X_test, index_test, y_test, self.max_life = get_n_cmapss_data_ (
                args = self.args,
                name = args.Data_id_N_CMAPSS )  # X_train, y_train, X_vali, y_vali, X_test, y_test, self.max_life = get_n_cmapss_data_(args=self.args, name=args.Data_id_N_CMAPSS)

        # elif self.args.dataset_name == 'XJTU' :
        #     X_train, y_train, X_vali, y_vali, X_test, y_test, self.max_life = get_xjtu_data_ (
        #         pre_process_type = "Vibration", root_dir = './XJTU/XJTU-SY_Bearing_Datasets/35Hz12kN',
        #         train_bearing_data_set = ["Bearing1_2", "Bearing1_3", "Bearing1_4", "Bearing1_5"],
        #         test_bearing_data_set = ["Bearing1_1"], STFT_window_len = 256, STFT_overlap_num = 32,
        #         window_length = args.input_length,
        #         validation_rate = 0.1 )  # class Transpose(nn.Module):  #     def __init__(self):  #         super(Transpose, self).__init__()  #     def forward(self, x):  #         return x.transpose(-1, -2)  #  # self.input_linear = nn.Sequential(nn.Linear(32768, 240, dtype=torch.double),  #                                   nn.ReLU(),  #                                   Transpose(),  #                                   nn.BatchNorm1d(240, dtype=torch.double),  #                                   Transpose()  #                                   ).to(self.device)
        else :
            raise ValueError ( 'without corresponding dataset' )

        train_data_set = eval ( self.args.dataset_name + 'Data' ) ( X_train, index_train, y_train )
        vali_data_set = eval ( self.args.dataset_name + 'Data' ) ( X_vali, index_vali, y_vali )
        test_data_set = eval ( self.args.dataset_name + 'Data' ) ( X_test, index_test, y_test )

        input_fea = X_test.shape[-1]
        # if self.args.dataset_name == 'XJTU':
        #     input_fea = 240

        train_data_loader = DataLoader ( dataset = train_data_set, batch_size = args.batch_size, shuffle = True, num_workers = 0, drop_last = True )
        vali_data_loader = DataLoader ( dataset = vali_data_set, batch_size = args.batch_size, shuffle = False, num_workers = 0, drop_last = True )
        test_data_loader = DataLoader ( dataset = test_data_set, batch_size = args.batch_size, shuffle = False, num_workers = 0, drop_last = False )

        return train_data_set, train_data_loader, vali_data_set, vali_data_loader, test_data_set, test_data_loader, input_fea

        #  funnction of load CMPASS Dataset

    def save_hparam(self) :
        # args: args from argparse return
        value2save = {k : v for k, v in vars ( self.args ).items () if
                      not k.startswith ( '__' ) and not k.endswith ( '__' )}
        # 删除影响使用的参数，以便加载
        del_key = ['train', 'resume', 'save_path', 'resume_path', 'batch_size', 'train_epochs', 'learning_rate']
        for key in del_key :
            del value2save[key]

        with open ( os.path.join ( self.save_path, 'hparam.yaml' ), 'a+' ) as f :
            f.write ( yaml.dump ( value2save ) )

    def _get_path(self) :
        if not os.path.exists ( './logs/' ) :
            os.makedirs ( './logs/' )

        exp_id = self.args.save_path
        # save address
        if self.args.dataset_name == 'CMAPSS' :
            data = self.args.Data_id_CMAPSS
        elif self.args.dataset_name == 'N_CMAPSS' :
            data = self.args.Data_id_N_CMAPSS
        else :
            data = self.args.dataset_name
        self.path = './logs/' + data
        if not os.path.exists ( self.path ) :
            os.makedirs ( self.path )

        self.model_path = self.path + '/' + self.args.model_name
        if not os.path.exists ( self.model_path ) :
            os.makedirs ( self.model_path )

        if exp_id is not None and exp_id != 'None' and exp_id != 'none' :
            self.save_path = self.model_path + '/' + exp_id
            if self.args.train :
                if os.path.exists ( self.save_path ) :
                    shutil.rmtree ( self.save_path )
                os.makedirs ( self.save_path )

        else :
            # 如为None则自动加一
            path_list = os.listdir ( self.model_path )
            if path_list == [] :
                self.save_path = self.model_path + '/exp0'

            else :
                path_list = [int ( idx[3 :] ) for idx in path_list]
                self.save_path = self.model_path + '/exp' + str ( max ( path_list ) + 1 )

            os.makedirs ( self.save_path )

    def _load_checkpoint(self) :
        self.checkpoint_dir = self.model_path + '/' + self.args.resume_path + '/best_checkpoint.pth'
        if os.path.exists ( self.checkpoint_dir ) :
            check_point = torch.load ( self.checkpoint_dir )
            self.model.load_state_dict ( check_point )
        else :
            raise print ( 'checkpoint is not exists' )

        yaml_dir = self.model_path + '/' + self.args.resume_path + '/hparam.yaml'
        with open ( yaml_dir, 'r', encoding = 'utf-8' ) as f :
            yml = yaml.load ( f.read (), Loader = yaml.FullLoader )
            key2load = [k for k in yml.keys ()]
            for k in key2load :
                # 重赋值
                exec ( 'self.args.' + k + '=yml[k]' )
    def add_sensor_noise(self,signal, noise_level=0.05, cutoff_ratio=0.5):
        """
        Adds realistic high-frequency vibration noise to multivariate sensor signals (GPU-compatible).

        Args:
            signal: torch.Tensor, shape (B, T, D)
            noise_level: float, noise std as a fraction of signal std (e.g., 0.05)
            cutoff_ratio: float in (0, 1), high-pass cutoff relative to Nyquist freq (e.g., 0.5 keeps >50% high-freq components)

        Returns:
            noisy_signal: torch.Tensor, shape (B, T, D)
        """
        B, T, D = signal.shape

        # Estimate std per feature (avoid broadcasting issues)
        signal_std = signal.std(dim=(0, 1), keepdim=True).clamp_min(1e-8)

        # Generate Gaussian noise on GPU
        noise = torch.randn_like(signal) * self.noise_std ( signal_std , noise_level )

        # Apply FFT-based high-pass filter
        noise_freq = torch.fft.rfft(noise, dim=1)
        freqs = torch.linspace(0, 1, noise_freq.shape[1], device=signal.device)

        # Create high-pass mask (1 for high-freq, 0 for low-freq)
        mask = (freqs >= cutoff_ratio).float().view(1, -1, 1)
        noise_freq_filtered = noise_freq * mask

        # Inverse FFT to return to time domain
        noise_high = torch.fft.irfft(noise_freq_filtered, n=T, dim=1)

        # Add high-frequency noise to the signal
        noisy_signal = signal + noise_high
        return noisy_signal


    def noise_std(self, signal_std, noise_level):
        """Helper to compute noise std tensor."""
        return noise_level * signal_std

    def start(self) :
        epoch_times = []
        if self.args.train :
            # how many step of train and validation:
            train_steps = len ( self.train_loader )
            vali_steps = len ( self.vali_loader )
            print ( "train_steps: ", train_steps )
            print ( "validaion_steps: ", vali_steps )

            # initial early stopping
            early_stopping = EarlyStopping ( patience = self.args.early_stop_patience, verbose = True )

            # initial learning rate
            learning_rate_adapter = adjust_learning_rate_class ( self.args, True )
            # choose optimizer
            self.model_optim = self._select_optimizer ()

        if self.args.loss_type == 'MSE':
            self.loss_criterion = nn.MSELoss()  # 使用均方误差损失
        elif self.args.loss_type == 'MAE':
            self.loss_criterion = nn.L1Loss()  # 使用平均绝对误差损失
        elif self.args.loss_type == 'QUAN':
            self.loss_criterion = QuantileLoss(quantile=0.3)  # 让模型保守预测
        elif self.args.loss_type == 'Huber':
            self.loss_criterion = HuberLoss(delta=1.0)

        if self.args.resume :
            print ( 'load checkpoint' )
            self._load_checkpoint ()
        else :
            print ( 'random init' )

        if self.args.train :
            self.save_hparam ()
            # training process
            print ( "start training" )
            seed = self.args.seed
            torch.manual_seed ( seed )
            torch.cuda.manual_seed ( seed )
            torch.cuda.manual_seed_all ( seed )
            random.seed ( seed )
            np.random.seed ( seed )

            # torch.backends.cudnn.deterministic = True
            # torch.backends.cudnn.benchmark = False

            for epoch in range ( self.args.train_epochs ) :
                # training process
                train_loss, epoch_time = self.training ()
                epoch_times.append(epoch_time)
                # validation process:
                vali_loss = self.validation ( self.vali_loader, self.loss_criterion )

                print ( "Epoch: {0}, Steps: {1} | Train Loss: {2:.7f} Vali Loss: {3:.7f}. it takse {4:.7f} seconds".format (epoch + 1, train_steps, train_loss, vali_loss, epoch_time ) )

                # At the end of each epoch, Determine if we need to stop and adjust the learning rate
                early_stopping ( vali_loss, self.model, self.save_path )
                if early_stopping.early_stop :
                    print ( "Early stopping" )
                    break
                learning_rate_adapter ( self.model_optim, vali_loss )

            # 读取最优的参数
            check_point = torch.load ( self.save_path + '/' + 'best_checkpoint.pth' )
            self.model.load_state_dict ( check_point )
        avg_epoch_time = sum(epoch_times) / len(epoch_times) if len(epoch_times) > 0 else 0
        print(f"Average epoch time: {avg_epoch_time:.2f}s")
        # test:
        torch.cuda.synchronize()  # Ensure all CUDA ops are complete before timing
        start_time = time()
        average_enc_loss, average_enc_overall_loss, overall_score = self.test ( self.test_loader )
        torch.cuda.synchronize()  # Again wait for all CUDA ops to finish
        end_time = time()
        inference_time = end_time - start_time

        print ( f"{self.args.dataset_name}: RMSE test performace of enc is: ", average_enc_loss, " of enc overall is: ",
                average_enc_overall_loss, 'socre of'
                                          'enc', overall_score )
        if self.args.dataset_name == 'CMAPSS' :
            dataset = self.args.Data_id_CMAPSS
            test_dataset = self.args.Data_id_CMAPSS_test
        elif self.args.dataset_name == 'N_CMAPSS' :
            dataset = self.args.Data_id_N_CMAPSS
            test_dataset = self.args.Data_id_N_CMAPSS
        else :
            dataset = self.args.dataset_name + self.args.Data_id_XJTU
            test_dataset = self.args.dataset_name + self.args.Data_id_XJTU

        log_path = './logs/'+dataset+'experimental_logs.csv'
        if not os.path.exists ( log_path ) :
            table_head = [
                ['train_dataset','test_dataset', 'model', "trainable_parameters", 'time','inference_time', 'LR', 'batch_size', 'loss_type', 'best_last_RMSE', 'score',
                 'windowsize', 'd_model','train', 'savepath', 'resume','resumepath', 'info']
            ]
            write_csv ( log_path, table_head, 'w+' )

        time_now = datetime.datetime.now ().strftime ( '%Y%m%d-%H%M%S' )  # 获取当前系统时间

        resume_dir = self.checkpoint_dir if self.args.resume else None

        if self.args.train :
            a_log = [
            {'train_dataset': dataset,'test_dataset' : test_dataset, 'model' : self.args.model_name, 'trainable_parameters': self.trainable_parameters, 'time' : time_now,
             'inference_time':avg_epoch_time, 'LR' : self.args.learning_rate,'batch_size' : self.args.batch_size, 'loss_type':self.args.loss_type, 'best_last_RMSE' : average_enc_loss,
             'score' : overall_score,'windowsize' : self.args.input_length, 'hidden_dim' : self.args.hidden_dim, 'train' : self.args.train, 'savepath' : self.save_path,
             'resume' : self.args.resume, 'resumepath' : resume_dir, 'info' : self.args.info}]
            write_csv_dict ( log_path, a_log, 'a+' )

    def training(self) :
        start_time = time ()

        iter_count = 0
        train_loss = []

        self.model.train ()
        for i, (batch_x, idxs_x, batch_y) in enumerate ( tqdm ( self.train_loader ) ) :
            iter_count += 1
            self.model_optim.zero_grad ()

            batch_x = batch_x.to ( self.device )  # [B,window_size,D]
            # if self.args.add_noise :
            #     batch_x= self.add_sensor_noise(batch_x, self.args.noise_level_train )
            # if self.args.dataset_name == 'XJTU':
            #     batch_x = self.input_linear(batch_x)
            batch_y = batch_y.to ( self.device )  # [B,1]

            if self.args.is_minmax :

                # 只预测窗口内的最后一个rul
                batch_y_norm = batch_y / self.max_life
                _, outputs = self.model ( batch_x, idxs_x )
                loss = self.loss_criterion ( outputs, batch_y_norm )

            else :

                _, outputs = self.model ( batch_x, idxs_x )
                loss = self.loss_criterion ( outputs, batch_y )

            train_loss.append ( loss.item () )
            loss.backward ()
            self.model_optim.step ()  # ------------------------------------------------

        end_time = time ()
        epoch_time = end_time - start_time
        train_loss = np.average ( train_loss )  # avgerage loss

        return train_loss, epoch_time

    # ---------------------------------- validation function -----------------------------------------
    def validation(self, vali_loader, criterion) :
        self.model.eval ()
        val_losses = []

        for i, (batch_x, idx_x, batch_y) in enumerate ( vali_loader ) :
            batch_x = batch_x.to ( self.device )
            # if self.args.add_noise :
            #     batch_x= self.add_sensor_noise(batch_x, self.args.noise_level_train )
            # if self.args.dataset_name == 'XJTU':
            #     batch_x = self.input_linear(batch_x)
            batch_y = batch_y.to ( self.device )

            if self.args.is_minmax :
                batch_y_norm = batch_y / self.max_life
                _, outputs = self.model ( batch_x, idx_x )
                loss = self.loss_criterion ( outputs, batch_y_norm )

            else :
                _, outputs = self.model ( batch_x, idx_x )
                loss = self.loss_criterion ( outputs, batch_y )

            val_losses.append ( loss.item () )

        average_vali_loss = np.average ( val_losses )

        self.model.train ()
        return average_vali_loss

    # ----------------------------------- test function ------------------------------------------
    def test(self, test_loader) :
        self.model.eval ()
        enc_pred = []
        gt = []
        for i, (batch_x, idx_x, batch_y) in enumerate ( test_loader ) :
            batch_x = batch_x.to ( self.device )
            if self.args.add_noise :
                batch_x= self.add_sensor_noise(batch_x, self.args.noise_level_test)
            # if self.args.dataset_name == 'XJTU':
            #     batch_x = self.input_linear(batch_x)
            batch_y = batch_y.to ( self.device )
            idx_x = idx_x.to ( self.device )

            if self.args.is_minmax :
                _, outputs = self.model ( batch_x, idx_x )
                outputs = outputs * self.max_life

            else :
                _, outputs = self.model ( batch_x, idx_x )  # outputs[B,window_size]

            batch_y = batch_y.detach ().cpu ().numpy ()
            enc = outputs.detach ().cpu ().numpy ()

            if self.args.dataset_name == 'XJTU' and self.args.is_minmax :
                enc = enc / self.max_life
                batch_y = batch_y / self.max_life

            if not np.isfinite(enc).all():
                print(f"Invalid output detected in batch {i}, replacing with zeros")
                enc = np.nan_to_num(enc, nan=0.0, posinf=200.0, neginf=0.0) #np.nan_to_num(enc)
            gt.append ( batch_y )
            enc_pred.append ( enc )


        gt = np.concatenate ( gt ).reshape ( -1, 1 )
        enc_pred = np.concatenate ( enc_pred ).reshape ( -1, 1 )

        if self.args.save_test :
            result_path = self.save_path + '/result.npz'
            np.savez ( result_path, test_preds = enc_pred, test_trues = gt, )

        # 算的就是RMSE
        # Check for invalid values
        # if np.isnan(enc_pred).any() or np.isnan(gt).any():
        #     print("NaN detected in enc_pred or gt")
        #     enc_pred = np.nan_to_num(enc_pred, nan=200.0, posinf=0.0, neginf=0.0)
        # if np.isinf(enc_pred).any() or np.isinf(gt).any():
        #     print("Inf detected in enc_pred or gt")
        #     gt = np.nan_to_num(gt, nan=0.0, posinf=125.0, neginf=0.0)
        average_enc_loss = np.sqrt ( mean_squared_error ( enc_pred, gt ) )
        average_enc_overall_loss = np.sqrt ( mean_squared_error ( enc_pred, gt ) )
        # 计算score
        overall_score = self.score_compute ( enc_pred, gt )

        return average_enc_loss, average_enc_overall_loss, overall_score


    def measure_inference_time(self, num_runs=200, warmup=10):
        self.model.eval ()

        # Warm-up runs (not measured)
        print(f"Warming up for {warmup} runs...")
        with torch.no_grad():
            for _ in range(warmup):
                # Your existing test function handles the batch format correctly
                _, _, _ = self.test(self.test_loader)

        # Measure inference time
        inference_times = []

        with torch.no_grad():
            for run in range(num_runs):
                torch.cuda.synchronize()
                start_time = time()

                # Run your existing test function
                average_enc_loss, average_enc_overall_loss, overall_score = self.test(self.test_loader)

                torch.cuda.synchronize()
                end_time = time()

                inference_time = end_time - start_time
                inference_times.append(inference_time)

        # Calculate statistics
        inference_times = np.array(inference_times)
        inference_times_ms = inference_times * 1000
        mean_ms = np.mean(inference_times_ms)
        std_ms = np.std(inference_times_ms)

        print("\n" + "="*50)
        print(f"Inference Time Statistics of {self.args.model_name} for ({num_runs} runs):{mean_ms:.2f} {std_ms:.2f}")

        return inference_times
    def score_compute(self, pred, gt) :
        # pred [B] gt[B]
        B = pred.shape
        score = 0
        if self.args.dataset_name == 'XJTU' :
            score_list = np.where ( pred - gt < 0, np.exp ( (gt - pred) * np.log ( 0.5 ) / (gt * 20) ),
                                    np.exp ( -(gt - pred) * np.log ( 0.5 ) / (gt * 5) ) )
        else :
            score_list = np.where ( pred - gt < 0, np.exp ( -(pred - gt) / 13 ) - 1, np.exp ( (pred - gt) / 10 ) - 1 )
        # 这里有的paper求均值，有的求和。实验里面先全都求和计算score
        if self.args.dataset_name == 'CMAPSS' :
            score = np.sum ( score_list )
        else :
            score = np.mean ( score_list )
        return score


class QuantileLoss(nn.Module):
    def __init__(self, quantile=0.1):
        super(QuantileLoss, self).__init__()
        self.quantile = quantile

    def forward(self, pred, target):
        errors = target - pred
        loss = torch.max(
            (self.quantile - 1) * errors,
            self.quantile * errors
        )
        return torch.mean(loss)

class HuberLoss(nn.Module):
    def __init__(self, delta=1.0):
        super(HuberLoss, self).__init__()
        self.delta = delta

    def forward(self, pred, target):
        errors = target - pred
        abs_errors = torch.abs(errors)

        # Quadratic loss for small errors, linear loss for large errors
        quadratic = 0.5 * errors ** 2
        linear = self.delta * (abs_errors - 0.5 * self.delta)

        loss = torch.where(abs_errors <= self.delta, quadratic, linear)
        return torch.mean(loss)