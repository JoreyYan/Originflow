import os
import torch
import torch.nn as nn
import hydra
import tqdm
import re
from chroma.data.protein import Protein
from typing import Optional
from data.interpolant import Interpolant_10
from models.flow_model import FlowModel_binder, FlowModel_binder_sidechain,FlowModel_seqdesign
from data import utils as du
from data.pdb_dataloader import sPdbDataset
import numpy as np
import random
import datetime

from data.pdb_dataloader import calculate_interface_residues_vtarget

class Proflow(nn.Module):

    def __init__(
        self,
        cfg,
        weights_backbone: str = "named:public",
        weights_design: str = "named:public",
        device: Optional[str] = None,
        strict: bool = False,
        verbose: bool = False,
    ) -> None:
        super().__init__()

        import warnings

        warnings.filterwarnings("ignore")

        # If no device is explicity specified automatically set device
        if device is None:
            if torch.cuda.is_available():
                self.device = "cuda"
            else:
                self.device = "cpu"

        self._exp_cfg=cfg.experiment
        self._inf_cfg=cfg.inference

        self._model = FlowModel_binder(cfg.model).to(self.device)
        self._sidechain = FlowModel_binder_sidechain(cfg.model).to(self.device)



        self._load_from_state_dict()
        self._load_from_state_dict_forsidechain()

        self._model.eval()
        self._sidechain.eval()
        self.Proflow = Interpolant_10(cfg.interpolant)

    def _load_from_state_dict(self, ) -> None:
        print('load from state dict')
        checkpoint = torch.load( self._inf_cfg.ckpt_path)
        original_state_dict = checkpoint['state_dict']
        # 加载权重之前，先调整键名
        adjusted_state_dict = {k[len("model."):]: v for k, v in original_state_dict.items() if k.startswith("model.")}

        # 创建更新后的模型实例
        # 修改原始状态字典以适应新模型（如果需要）
        # 例如，删除不再存在的层的权重或重命名某些键
        # updated_state_dict = {key: value for key, value in adjusted_state_dict.items() if
        #                       key in self._model.state_dict()}

        # 加载匹配的权重到新模型
        self._model.load_state_dict(adjusted_state_dict, strict=True)
        print('load from state dict finished')


    def _load_from_state_dict_forsidechain(self, ) -> None:
        print('load from state dict')
        checkpoint = torch.load( self._inf_cfg.sidechain_path)
        original_state_dict = checkpoint['state_dict']
        # 加载权重之前，先调整键名
        adjusted_state_dict = {k[len("model."):]: v for k, v in original_state_dict.items() if k.startswith("model.")}

        # 创建更新后的模型实例
        # 修改原始状态字典以适应新模型（如果需要）
        # 例如，删除不再存在的层的权重或重命名某些键
        # updated_state_dict = {key: value for key, value in adjusted_state_dict.items() if
        #                       key in self._model.state_dict()}

        # 加载匹配的权重到新模型
        self._sidechain.load_state_dict(adjusted_state_dict, strict=True)
        print('side chain load from state dict finished')

    def sample(self,sample_length):


        self.Proflow.set_device(self.device)
        X,C,S = self.Proflow.hybrid_Complex_sample(
            1, sample_length, self._model
        )

        p = Protein.from_XCS(X, C, S, )
        p.to_PDB(str(sample_length[0])+'_monomer.pdb')


    def sample_binder(self,Target=0,design_num=1):
        ref_pdb = './output'

        model_name=self._exp_cfg.warm_start.split('/')[-3]


        design_name=ref_pdb.split('/')[-1].split('.')[0]
        design_path='./output'
        ref_path='./output'
        # 检查文件是否存在
        if os.path.exists(ref_path):
            # 如果文件存在，执行的操作
            print("文件存在。")
        else:
            from data.collect_pkl import colletdata
            ref_path=colletdata()

        folder_path=design_path+model_name+'_monomer/'
        # 检查文件夹是否存在
        if not os.path.exists(folder_path):
            # 如果文件夹不存在，则创建文件夹
            os.makedirs(folder_path)
            print(f"文件夹'{folder_path}'已创建。")
        else:
            # 如果文件夹已存在
            print(f"文件夹'{folder_path}'已存在。")


        PdbDataset=sPdbDataset(ref_path, is_training=False)


        for ref_data in PdbDataset:
            # ref_data = du.read_pkl(ref_pdb)
            # 为每个Tensor增加一个空白维度
            del ref_data['csv_idx']
            ref_data = {
                key: torch.tensor(value).unsqueeze(0).to(self.device) 
                if isinstance(value, np.ndarray) else value 
                for key, value in ref_data.items()
            }

            com_idx=ref_data['com_idx']
            binder_mask=com_idx!=Target
            binder_mask=binder_mask.to(self.device)

            self.Proflow.set_device(self.device)
            noisy_batch = self.Proflow.corrupt_batch_binder(ref_data, 'fp32', binder_mask,t=0,design=True)



            samples = self.Proflow.hybrid_binder_sample(
                self._model,
                noisy_batch

             )
            X=samples[0]
            C = samples[1]
            S = samples[2]
            BF = samples[3]


            p = Protein.from_XCSB(X, C, S, BF)
            p.to_PDB(folder_path
            +design_name+'_'+str(design_num)+'_design.pdb')

    def sample_binder_withside(self,Target=0,design_num=1):
        # ref_pdb = './output'

        model_name=self._exp_cfg.warm_start.split('/')[-3]


        design_name='5o45'
        design_path='./output'
        ref_path='./output'
        # 检查文件是否存在
        if os.path.exists(ref_path):
            # 如果文件存在，执行的操作
            print("文件存在。")
        else:
            from data.collect_pkl import colletdata
            ref_path=colletdata()

        folder_path=design_path+model_name+'_sample_binder_withside/'
        # 检查文件夹是否存在
        if not os.path.exists(folder_path):
            # 如果文件夹不存在，则创建文件夹
            os.makedirs(folder_path)
            print(f"文件夹'{folder_path}'已创建。")
        else:
            # 如果文件夹已存在
            print(f"文件夹'{folder_path}'已存在。")


        PdbDataset=sPdbDataset(ref_path, is_training=False)


        for ref_data in PdbDataset:
            # ref_data = du.read_pkl(ref_pdb)
            # 为每个Tensor增加一个空白维度
            del ref_data['csv_idx']
            ref_data = {
                key: torch.tensor(value).unsqueeze(0).to(self.device) 
                if isinstance(value, np.ndarray) else value 
                for key, value in ref_data.items()
            }

            com_idx=ref_data['com_idx']
            binder_mask=com_idx!=Target
            binder_mask=binder_mask.to(self.device)

            self.Proflow.set_device(self.device)
            noisy_batch = self.Proflow.corrupt_batch_binder(ref_data, 'fp32', binder_mask,t=0,design=True)

            noisy_batch['ss']=noisy_batch['ss']*binder_mask
            noisy_batch['aatype'] = noisy_batch['aatype'] * binder_mask
            noisy_batch['chi'] = noisy_batch['chi'] * binder_mask[..., None]
            noisy_batch['atoms14_b_factors'] = noisy_batch['atoms14_b_factors'] * binder_mask[..., None]

            # sample str and seq and same time
            samples = self.Proflow.hybrid_binder_side_sample(
                self._model,
                noisy_batch,
                self._sidechain

             )
            X=samples[0]
            C = samples[1]
            S = samples[2]
            BF = samples[3]

            #design side


            p = Protein.from_XCSB(X, C, S, BF)
            p.to_PDB(folder_path
            +design_name+'_'+str(design_num)+'_design.pdb')
    def sample_binder_withside_randomlen(self,Target=0,design_num=1,min_length=30):
        # ref_pdb = './output'

        model_name=self._exp_cfg.warm_start.split('/')[-3]



        design_path='./output'
        ref_path='./output'

        design_name=design_path.split('/')[-2]
        # 检查文件是否存在
        if os.path.exists(ref_path):
            # 如果文件存在，执行的操作
            print("文件存在。")
        else:
            from data.collect_pkl import colletdata
            ref_path=colletdata()

        folder_path=design_path+model_name+'_random_min_seq_no_noise'+str(min_length)+'/'
        # 检查文件夹是否存在
        if not os.path.exists(folder_path):
            # 如果文件夹不存在，则创建文件夹
            os.makedirs(folder_path)
            print(f"文件夹'{folder_path}'已创建。")
        else:
            # 如果文件夹已存在
            print(f"文件夹'{folder_path}'已存在。")


        PdbDataset=sPdbDataset(ref_path, is_training=False)


        for ref_data in PdbDataset:
            # ref_data = du.read_pkl(ref_pdb)
            # 为每个Tensor增加一个空白维度
            del ref_data['csv_idx']

            # 获取com_idx并创建binder_mask
            com_idx=ref_data['com_idx']
            binder_mask=com_idx!=Target    # pos need to redesign
            binder_mask=binder_mask.to(self.device)

            # 获取目标长度和最小长度
            # 找到目标部分的起点
            target_start_idx = torch.where(binder_mask == False)[0].min().item()
            target_length = (1-binder_mask.cpu().numpy()).sum()


            # 随机采样一个长度
            sample_length = target_length#random.randint(min_length, target_length)

            # 随机选择连续的sample_length个位置，保证从目标起点开始
            start_idx = random.randint(target_start_idx, target_start_idx + target_length - sample_length)
            end_idx = start_idx + sample_length

            # 重新取连续的sample_length个位置，对于目标部分获取start_idx:end_idx之间的数据，非目标部分保留所有数据
            ref_data_resample = {}
            for key, value in ref_data.items():
                if value.shape[0] > target_start_idx:  # 确保 key 具有足够的长度
                    ref_data_resample[key] = torch.cat(
                        [value[ :target_start_idx, ...], value[ start_idx:end_idx, ...]], dim=0).unsqueeze(0).to(
                        self.device)
                else:
                    ref_data_resample[key] = value.unsqueeze(0).to(self.device)

            # re获取com_idx并创建binder_mask
            com_idx = ref_data_resample['com_idx']
            binder_mask = com_idx != Target
            binder_mask = binder_mask.to(self.device)

            self.Proflow.set_device(self.device)
            noisy_batch = self.Proflow.corrupt_batch_binder(ref_data_resample, 'fp32', binder_mask,t=0,design=True)

            noisy_batch['ss']=noisy_batch['ss']*binder_mask
            noisy_batch['aatype'] = noisy_batch['aatype'] * binder_mask
            noisy_batch['chi'] = noisy_batch['chi'] * binder_mask[..., None]
            noisy_batch['atoms14_b_factors'] = noisy_batch['atoms14_b_factors'] * binder_mask[..., None]

            # sample str and seq and same time
            samples = self.Proflow.hybrid_binder_side_sample(
                self._model,
                noisy_batch,
                self._sidechain

             )
            X=samples[0]
            C = samples[1]
            S = samples[2]
            BF = samples[3]

            #design side


            p = Protein.from_XCSB(X, C, S, BF)
            p.to_PDB(folder_path
            +design_name+'_'+str(design_num)+f'_{sample_length}_design.pdb')


    def sample_binder_withside_randomlen_motifsample(self,Target=0,design_num=1,min_length=30):
        # ref_pdb = './output'

        model_name=self._exp_cfg.warm_start.split('/')[-3]



        design_path='./output'
        ref_path='./output'

        design_name=design_path.split('/')[-1]
        # 检查文件是否存在
        if os.path.exists(ref_path):
            # 如果文件存在，执行的操作
            print("文件存在。")
        else:
            from data.collect_pkl import colletdata
            ref_path=colletdata()

        folder_path=design_path+model_name+'_random_min_seq_noise'+str(min_length)+'/'
        # 检查文件夹是否存在
        if not os.path.exists(folder_path):
            # 如果文件夹不存在，则创建文件夹
            os.makedirs(folder_path)
            print(f"文件夹'{folder_path}'已创建。")
        else:
            # 如果文件夹已存在
            print(f"文件夹'{folder_path}'已存在。")


        PdbDataset=sPdbDataset(ref_path, is_training=False)


        for ref_data in PdbDataset:
            # ref_data = du.read_pkl(ref_pdb)
            # 为每个Tensor增加一个空白维度
            del ref_data['csv_idx']

            # 获取com_idx并创建binder_mask
            com_idx=ref_data['com_idx']
            binder_mask=com_idx!=Target    # pos need to redesign
            binder_mask=binder_mask.to(self.device)

            # 获取目标长度和最小长度
            # 找到目标部分的起点
            target_start_idx = torch.where(binder_mask == False)[0].min().item()
            target_length = (1-binder_mask.cpu().numpy()).sum()


            # 随机采样一个长度
            sample_length = random.randint(min_length, target_length)

            # 随机选择连续的sample_length个位置，保证从目标起点开始
            start_idx = random.randint(target_start_idx, target_start_idx + target_length - sample_length)
            end_idx = start_idx + sample_length

            # 重新取连续的sample_length个位置，对于目标部分获取start_idx:end_idx之间的数据，非目标部分保留所有数据
            ref_data_resample = {}
            for key, value in ref_data.items():
                if value.shape[0] > target_start_idx:  # 确保 key 具有足够的长度
                    ref_data_resample[key] = torch.cat(
                        [value[ :target_start_idx, ...], value[ start_idx:end_idx, ...]], dim=0).unsqueeze(0).to(
                        self.device)
                else:
                    ref_data_resample[key] = value.unsqueeze(0).to(self.device)

            # re获取com_idx并创建binder_mask
            com_idx = ref_data_resample['com_idx']
            binder_mask = com_idx != Target
            binder_mask = binder_mask.to(self.device)

            self.Proflow.set_device(self.device)
            noisy_batch = self.Proflow.corrupt_batch_binder(ref_data_resample, 'fp32', binder_mask,t=0,design=True)

            noisy_batch['ss']=noisy_batch['ss']*binder_mask
            noisy_batch['aatype'] = noisy_batch['aatype'] * binder_mask
            noisy_batch['chi'] = noisy_batch['chi'] * binder_mask[..., None]
            noisy_batch['atoms14_b_factors'] = noisy_batch['atoms14_b_factors'] * binder_mask[..., None]

            # sample str and seq and same time
            samples = self.Proflow.hybrid_binder_side_sample(
                self._model,
                noisy_batch,
                self._sidechain

             )
            X=samples[0]
            C = samples[1]
            S = samples[2]
            BF = samples[3]

            #design side


            p = Protein.from_XCSB(X, C, S, BF)
            p.to_PDB(folder_path
            +design_name+'_'+str(design_num)+f'_{sample_length}_design.pdb')

    def sample_binder_bylength(self,Target=3,design_num=1,Length=100):
        """
        根据指定长度生成binder序列。

        Args:
            Target (int): 指定要重新设计的链的索引。这个参数标识哪条链需要被重新设计，
                         而不是靶点蛋白的链。例如，如果Target=3，那么com_idx=3的链会被重新设计，
                         而其他链（包括靶点蛋白）会保持不变。
            design_num (int): 要设计的序列数量
            Length (int): 期望的序列长度

        Returns:
            生成的binder序列和相关信息
        """
        model_name=self._inf_cfg.ckpt_path.split('/')[-3]

        design_class_name = '1bj1'
        design_path = './output'
        ref_path = './output'
        # 检查文件是否存在
        if os.path.exists(ref_path):
            # 如果文件存在，执行的操作
            print("文件存在。")
        else:
            from data.collect_pkl import colletdata
            ref_path=colletdata()

        folder_path=design_path+model_name+'_bylen_pdbbind_'+'/'
        # 检查文件夹是否存在
        if not os.path.exists(folder_path):
            # 如果文件夹不存在，则创建文件夹
            os.makedirs(folder_path)
            print(f"文件夹'{folder_path}'已创建。")
        else:
            # 如果文件夹已存在
            print(f"文件夹'{folder_path}'已存在。")


        PdbDataset=sPdbDataset(ref_path, is_training=False)



        for i in range(len(PdbDataset)):#PdbDataset:
            design_name=design_class_name+'_'#+str(native[i])
            ref_data=PdbDataset[i]
            # ref_data = du.read_pkl(ref_pdb)
            # 为每个Tensor增加一个空白维度
            ref_data = {
                key: torch.tensor(value).unsqueeze(0).to(self.device)
                if isinstance(value, np.ndarray) else value
                for key, value in ref_data.items()
            }



            com_idx=ref_data['com_idx']
            Target=torch.tensor(Target,device=com_idx.device)
            fixed_mask = ~torch.isin(com_idx, Target)

            #make new com_idx
            desgin_comidx=Target[0]
            binder_com_idx=torch.ones(size=(com_idx.shape[0],Length),device=self.device)*desgin_comidx


            new_com_idx=torch.cat([com_idx[fixed_mask][None,:],binder_com_idx],dim=-1)

            if (~fixed_mask).sum()==0:
                target_chain=2
            else:
                target_chain=list(set(ref_data['chain_idx'][~fixed_mask].tolist()))[0]

            new_batch={
                'atoms14':torch.cat([ref_data['atoms14'][fixed_mask][None,:],torch.rand(size=(ref_data['atoms14'].shape[0],Length,ref_data['atoms14'].shape[2],ref_data['atoms14'].shape[3]),device=self.device)],dim=1),
                'atoms14_b_factors': torch.cat([ref_data['atoms14_b_factors'][fixed_mask][None,:], torch.rand(size=(
                ref_data['atoms14_b_factors'].shape[0], Length, ref_data['atoms14_b_factors'].shape[2]),device=self.device)],
                                     dim=1),
                'chi': torch.cat([ref_data['chi'][fixed_mask][None,:], torch.ones(size=(
                    ref_data['chi'].shape[0], Length, ref_data['chi'].shape[2]),device=self.device)],
                                               dim=1),

                'mask_chi': torch.cat([ref_data['mask_chi'][fixed_mask][None,:], torch.zeros(size=(
                    ref_data['mask_chi'].shape[0], Length, ref_data['mask_chi'].shape[2]),device=self.device)],
                                 dim=1),

                'chain_idx': torch.cat([ref_data['chain_idx'][fixed_mask][None,:], target_chain* torch.ones(size=(
                    ref_data['chain_idx'].shape[0], Length),device=self.device)],
                                 dim=1),

                'aatype': torch.cat([ref_data['aatype'][fixed_mask][None,:], 20 * torch.ones(size=(
                    ref_data['aatype'].shape[0], Length),device=self.device,dtype=torch.long)],
                                       dim=1),

                'ss': torch.cat([ref_data['ss'][fixed_mask][None,:],  torch.zeros(size=(
                    ref_data['ss'].shape[0], Length),device=self.device,dtype=torch.long)],
                                    dim=1),

                'res_idx': torch.cat([ref_data['res_idx'][fixed_mask][None,:], torch.range(1, Length).unsqueeze(0).to(self.device)],
                                dim=1),

                'res_mask': torch.cat([ref_data['res_mask'][fixed_mask][None,:],  torch.ones(size=(
                    ref_data['ss'].shape[0], Length),device=self.device)],
                                    dim=1),

                'com_idx': new_com_idx

            }

            fixed_mask = ~torch.isin(new_com_idx, desgin_comidx)
            fixed_mask = fixed_mask.to(self.device)

            # 设置设备
            self.Proflow.set_device(self.device)
            new_batch['fixed_mask'] = fixed_mask

            # 使用Proflow进行采样
            noisy_batch = self.Proflow.corrupt_batch_binder(
                new_batch, 'fp32', fixed_mask, design_num, t=0, design=True, path=design_path
            )

            # 生成样本
            samples = self.Proflow.hybrid_binder_sample(
                self._model,
                noisy_batch,
                num_steps=500,
            )

            # 解包样本
            X, C, S, BF = samples

            # 保存结果
            p = Protein.from_XCSB(X, C, S, BF)
            p.to_PDB(folder_path + design_name + '_' + str(design_num) + '_design.pdb')



    def sample_binder_bylength_reference(self,Target=0,design_num=1,Length=30,fixed_com_idx=[],hotspot=None):
        '''

        target: design target, the chain need to be redesign  comidx

        '''

        model_name=self._inf_cfg.ckpt_path.split('/')[-3]

        design_class_name='7rby'
        design_path='./output'
        ref_path='./output'
        # 检查文件是否存在
        if os.path.exists(ref_path):
            # 如果文件存在，执行的操作
            print("文件存在。")
        else:
            from data.collect_pkl import colletdata
            ref_path=colletdata()

        folder_path=design_path+model_name+'_bylen_pdbbind_'+'/'
        # 检查文件夹是否存在
        if not os.path.exists(folder_path):
            # 如果文件夹不存在，则创建文件夹
            os.makedirs(folder_path)
            print(f"文件夹'{folder_path}'已创建。")
        else:
            # 如果文件夹已存在
            print(f"文件夹'{folder_path}'已存在。")


        PdbDataset=sPdbDataset(ref_path, is_training=False)



        for i in range(len(PdbDataset)):#PdbDataset:
            design_name=design_class_name#+'_'+str(native[i])
            ref_data=PdbDataset[i]
            # ref_data = du.read_pkl(ref_pdb)
            # 为每个Tensor增加一个空白维度
            ref_data = {
                key: torch.tensor(value).unsqueeze(0).to(self.device) 
                if isinstance(value, np.ndarray) else value.unsqueeze(0).to(self.device)
                for key, value in ref_data.items()
            }


            design_index,_=calculate_interface_residues_vtarget(ref_data['atoms14'][0],ref_data['com_idx'][0],fixed_com_idx=fixed_com_idx,n=Length)

            com_idx=ref_data['com_idx']
            Target=torch.tensor(Target,device=com_idx.device)
            binder_mask = ~torch.isin(com_idx, Target)  # this is fixed

            #make new com_idx
            desgin_comidx=Target[0]
            binder_com_idx=torch.ones(size=(com_idx.shape[0],Length),device=self.device)*desgin_comidx


            new_com_idx=torch.cat([com_idx[binder_mask][None,:],binder_com_idx],dim=-1)
            target_chain=list(set(ref_data['chain_idx'][~binder_mask].tolist()))[0]

            new_batch={
                'atoms14':torch.cat((ref_data['atoms14'][binder_mask][None,:], ref_data['atoms14'][0][design_index].unsqueeze(0)),dim=1),
                'atoms14_b_factors': torch.cat([ref_data['atoms14_b_factors'][binder_mask][None,:], ref_data['atoms14_b_factors'][0][design_index].unsqueeze(0)],
                                     dim=1),
                'chi': torch.cat([ref_data['chi'][binder_mask][None,:], ref_data['chi'][0][design_index].unsqueeze(0)],
                                               dim=1),

                'mask_chi': torch.cat([ref_data['mask_chi'][binder_mask][None,:], ref_data['mask_chi'][0][design_index].unsqueeze(0)],
                                 dim=1),

                'chain_idx': torch.cat([ref_data['chain_idx'][binder_mask][None,:], target_chain* torch.ones(size=(
                    ref_data['chain_idx'].shape[0], Length),device=self.device)],
                                 dim=1),

                'aatype': torch.cat([ref_data['aatype'][binder_mask][None,:], 20 * torch.ones(size=(
                    ref_data['aatype'].shape[0], Length),device=self.device,dtype=torch.long)],
                                       dim=1),

                'ss': torch.cat([ref_data['ss'][binder_mask][None,:],  torch.zeros(size=(
                    ref_data['ss'].shape[0], Length),device=self.device,dtype=torch.long)],
                                    dim=1),

                'res_idx': torch.cat([ref_data['res_idx'][binder_mask][None,:], torch.range(1, Length).unsqueeze(0).to(self.device)],
                                dim=1),

                'res_mask': torch.cat([ref_data['res_mask'][binder_mask][None,:],  torch.ones(size=(
                    ref_data['ss'].shape[0], Length),device=self.device)],
                                    dim=1),

                'com_idx': new_com_idx

            }

            binder_mask= ~torch.isin(new_com_idx, desgin_comidx)
            binder_mask=binder_mask.to(self.device)

            self.Proflow.set_device(self.device)
            new_batch['fixed_mask']=binder_mask

            if hotspot :
                center_of_mass, centered_atoms14 = self.compute_center_of_mass(hotspot, new_batch['chain_idx'][0],
                                                                               new_batch['res_idx'][0],
                                                                               new_batch['atoms14'][0])
                new_batch['atoms14'] = centered_atoms14.unsqueeze(0)
                noisy_batch = self.Proflow.corrupt_batch_binder(new_batch, 'fp32', binder_mask, design_num, t=0,
                                                                design=False, path=design_path,hotspot=hotspot)

            else:
                noisy_batch = self.Proflow.corrupt_batch_binder(new_batch, 'fp32', binder_mask,design_num,t=0,design=False ,path=design_path  )



            samples = self.Proflow.hybrid_binder_sample(
                self._model,
                noisy_batch,
                num_steps=1000,

             )
            X=samples[0]
            C = samples[1]
            S = samples[2]
            BF = samples[3]


            p = Protein.from_XCSB(X, C, S, BF)
            p.to_PDB(folder_path
            +design_name+'_'+str(design_num)+'_design.pdb')


    def sample_binder_reference_chains(self, target_com_idx=1, reference_chains=[2], design_num=1, Length=100):
        """
        根据指定的目标com_idx和参考链生成binder序列。这个方法会保留指定的target_com_idx和reference_chains对应的部分，
        其余部分会被删除，然后添加新的待设计的binder部分。

        Args:
            target_com_idx (int): 指定靶点所在的com_idx，这部分是不会被修改的
            reference_chains (list): 要保留的参考链的chain_idx列表
            design_num (int): 要设计的序列数量
            Length (int): 期望的序列长度

        Returns:
            生成的binder序列和相关信息，结果会保存为PDB文件
        """
        model_name = self._inf_cfg.ckpt_path.split('/')[-3]
        design_class_name = '1bj1'
        design_path = './output'
        ref_path = './output'

        # 检查并创建文件
        if not os.path.exists(ref_path):
            from data.collect_pkl import colletdata
            ref_path = colletdata()

        # 创建输出文件夹
        folder_path = design_path + model_name + '_bylen_pdbbind_' + '/'
        os.makedirs(folder_path, exist_ok=True)

        PdbDataset = sPdbDataset(ref_path, is_training=False)

        for i in range(len(PdbDataset)):
            design_name = design_class_name + '_'
            ref_data = PdbDataset[i]
            
            # 转换数据到tensor
            ref_data = {
                key: torch.tensor(value).unsqueeze(0).to(self.device) 
                if isinstance(value, np.ndarray) else value.unsqueeze(0).to(self.device)
                for key, value in ref_data.items()
            }

            # 创建保留mask：保留目标com_idx和参考链的部分
            com_mask = (ref_data['com_idx'] == target_com_idx)
            # chain_mask = torch.zeros_like(ref_data['chain_idx'], dtype=torch.bool)
            # for chain in reference_chains:
            #     chain_mask = chain_mask | (ref_data['chain_idx'] == chain)
            
            # 合并mask：保留目标com_idx或参考链的部分
            keep_mask = com_mask#(com_mask | chain_mask)  # 移除batch维度

            del ref_data['csv_idx']
            # 过滤数据，只保留需要的部分
            # filtered_data = {}
            # for key, value in ref_data.items():
            #         filtered_data[key] = value[keep_mask]

            # from data.interpolant import save_pdb_chain
            # bb = filtered_data['atoms14'][..., :4, :].cpu().numpy()
            # chain_idx = filtered_data['chain_idx'].cpu().numpy()
            # save_pdb_chain(bb.reshape(-1, 3), chain_idx, 'test_1bj1.pdb')

            # 创建新的binder部分
            binder_com_idx =  1
            binder_chain_idx = reference_chains[0]

            binder_com_idx_pad=torch.ones(size=(Length,),device=ref_data['com_idx'].device)*binder_com_idx

            fixed_mask = keep_mask

            new_com_idx=torch.cat([ref_data['com_idx'][fixed_mask][None,:],binder_com_idx_pad],dim=-1).unsqueeze(0)


            # 合并原始数据和新的binder部分
            new_batch = {
                'atoms14': torch.cat([ref_data['atoms14'][fixed_mask][None, :], torch.rand(size=(
                ref_data['atoms14'].shape[0], Length, ref_data['atoms14'].shape[2], ref_data['atoms14'].shape[3]),
                                                                                           device=self.device)], dim=1),
                'atoms14_b_factors': torch.cat([ref_data['atoms14_b_factors'][fixed_mask][None, :], torch.rand(size=(
                    ref_data['atoms14_b_factors'].shape[0], Length, ref_data['atoms14_b_factors'].shape[2]),
                    device=self.device)],
                                               dim=1),
                'chi': torch.cat([ref_data['chi'][fixed_mask][None, :], torch.ones(size=(
                    ref_data['chi'].shape[0], Length, ref_data['chi'].shape[2]), device=self.device)],
                                 dim=1),

                'mask_chi': torch.cat([ref_data['mask_chi'][fixed_mask][None, :], torch.zeros(size=(
                    ref_data['mask_chi'].shape[0], Length, ref_data['mask_chi'].shape[2]), device=self.device)],
                                      dim=1),

                'chain_idx': torch.cat([ref_data['chain_idx'][fixed_mask][None, :], binder_chain_idx * torch.ones(size=(
                    ref_data['chain_idx'].shape[0], Length), device=self.device)],
                                       dim=1),

                'aatype': torch.cat([ref_data['aatype'][fixed_mask][None, :], 20 * torch.ones(size=(
                    ref_data['aatype'].shape[0], Length), device=self.device, dtype=torch.long)],
                                    dim=1),

                'ss': torch.cat([ref_data['ss'][fixed_mask][None, :], torch.zeros(size=(
                    ref_data['ss'].shape[0], Length), device=self.device, dtype=torch.long)],
                                dim=1),

                'res_idx': torch.cat(
                    [ref_data['res_idx'][fixed_mask][None, :], torch.range(1, Length).unsqueeze(0).to(self.device)],
                    dim=1),

                'res_mask': torch.cat([ref_data['res_mask'][fixed_mask][None, :], torch.ones(size=(
                    ref_data['ss'].shape[0], Length), device=self.device)],
                                      dim=1),

                'com_idx': new_com_idx

            }

            fixed_mask = ~torch.isin(new_com_idx, binder_chain_idx)
            fixed_mask = fixed_mask.to(self.device)

            # 设置设备
            self.Proflow.set_device(self.device)
            new_batch['fixed_mask'] = fixed_mask

            # 使用Proflow进行采样
            noisy_batch = self.Proflow.corrupt_batch_binder(
                new_batch, 'fp32', fixed_mask, design_num, t=0, design=True, path=design_path
            )

            # 生成样本
            samples = self.Proflow.hybrid_binder_sample(
                self._model,
                noisy_batch,
                num_steps=500,
            )

            # 解包样本
            X, C, S, BF = samples

            # 保存结果
            p = Protein.from_XCSB(X, C, S, BF)
            p.to_PDB(folder_path + design_name + '_' + str(design_num) + '_design.pdb')



    def sample_binder_bylength_hotspot(self,Target=[1],design_num=1,Length=30,hotspot=[],fixed_by_chain=None,design_class_name = '1bj1',        base_path = './output',        ref_path = './output'):
        '''
        根据指定的目标和热点残基生成binder序列。

        Args:
            Target (list): 设计目标的com_idx列表，指定需要被重新设计的复合物索引
            design_num (int): 设计序列的数量
            Length (int): 期望的序列长度
            hotspot (list): 热点残基列表，用于指定重要的相互作用位点
            fixed_by_chain (list, optional): 用于进一步控制设计目标。当一个com_idx包含多条链时，
                                           可以通过此参数指定只针对特定的链进行设计。
                                           例如：com_idx=1包含chain_idx=[1,2,3]，
                                           如果fixed_by_chain=[2]，则只会对chain_idx=2的部分进行设计，
                                           其他链即使在同一个com_idx中也会保持不变。
                                           默认为None，表示对指定com_idx的所有链都进行设计。

        Returns:
            生成的binder序列和相关信息，结果会保存为PDB文件
        '''
        model_name=self._inf_cfg.ckpt_path.split('/')[-3]



        
        # Determine folder based on parameters
        folder_suffix = '_'
        if len(hotspot) > 0:
            folder_suffix += '_with_hotspot'
        else:
            folder_suffix += '_no_hotspot'
            
        if fixed_by_chain is not None:
            folder_suffix += f'_fixed_chain_{",".join(map(str, fixed_by_chain))}'
        else:
            folder_suffix += '_only_com_idx'
            
        design_path = os.path.join(base_path, folder_suffix)
        if not os.path.exists(design_path):
            os.makedirs(design_path)
            


        # 检查文件是否存在
        if os.path.exists(ref_path):
            # 如果文件存在，执行的操作
            print("文件存在。")
        else:
            from data.collect_pkl import colletdata
            ref_path=colletdata()

        folder_path = os.path.join(design_path, f'{model_name}_by_sample_binder_bylength_hotspot_from90/')
        if not os.path.exists(folder_path):
            # 如果文件夹不存在，则创建文件夹
            os.makedirs(folder_path)
            


        PdbDataset = sPdbDataset(ref_path, is_training=False)

        for i in range(len(PdbDataset)):#PdbDataset:
            design_name=design_class_name+'_'#+str(native[i])
            ref_data=PdbDataset[i]
            # ref_data = du.read_pkl(ref_pdb)
            # 为每个Tensor增加一个空白维度
            ref_data = {
                key: torch.tensor(value).unsqueeze(0).to(self.device) 
                if isinstance(value, np.ndarray) else value.unsqueeze(0).to(self.device)
                for key, value in ref_data.items()
            }



            com_idx=ref_data['com_idx']
            Target=torch.tensor(Target,device=com_idx.device)
            fixed_mask = ~torch.isin(com_idx, Target)

            if fixed_by_chain is not None:
                chain_target = torch.tensor(fixed_by_chain, device=com_idx.device)
                fixed_chain=torch.isin(ref_data['chain_idx'], chain_target)

                fixed_mask=fixed_mask & fixed_chain

            #make new com_idx
            desgin_comidx=Target[0]
            binder_com_idx=torch.ones(size=(com_idx.shape[0],Length),device=com_idx[fixed_mask].device)*desgin_comidx



            new_com_idx=torch.cat([com_idx[fixed_mask][None,:],binder_com_idx],dim=-1)



            if (~fixed_mask).sum()==0:
                target_chain=2
            else:
                target_chain=list(set(ref_data['chain_idx'][~fixed_mask].tolist()))[0]

            new_batch={
                'atoms14':torch.cat([ref_data['atoms14'][fixed_mask][None,:],torch.rand(size=(ref_data['atoms14'].shape[0],Length,ref_data['atoms14'].shape[2],ref_data['atoms14'].shape[3]),device=self.device)],dim=1),
                'atoms14_b_factors': torch.cat([ref_data['atoms14_b_factors'][fixed_mask][None,:], torch.rand(size=(
                ref_data['atoms14_b_factors'].shape[0], Length, ref_data['atoms14_b_factors'].shape[2]),device=self.device)],
                                     dim=1),
                'chi': torch.cat([ref_data['chi'][fixed_mask][None,:], torch.ones(size=(
                    ref_data['chi'].shape[0], Length, ref_data['chi'].shape[2]),device=self.device)],
                                               dim=1),

                'mask_chi': torch.cat([ref_data['mask_chi'][fixed_mask][None,:], torch.zeros(size=(
                    ref_data['mask_chi'].shape[0], Length, ref_data['mask_chi'].shape[2]),device=self.device)],
                                 dim=1),

                'chain_idx': torch.cat([ref_data['chain_idx'][fixed_mask][None,:], target_chain* torch.ones(size=(
                    ref_data['chain_idx'].shape[0], Length),device=self.device)],
                                 dim=1),

                'aatype': torch.cat([ref_data['aatype'][fixed_mask][None,:], 20 * torch.ones(size=(
                    ref_data['aatype'].shape[0], Length),device=self.device,dtype=torch.long)],
                                       dim=1),

                'ss': torch.cat([ref_data['ss'][fixed_mask][None,:],  torch.zeros(size=(
                    ref_data['ss'].shape[0], Length),device=self.device,dtype=torch.long)],
                                    dim=1),

                'res_idx': torch.cat([ref_data['res_idx'][fixed_mask][None,:], torch.range(1, Length).unsqueeze(0).to(self.device)],
                                dim=1),

                'res_mask': torch.cat([ref_data['res_mask'][fixed_mask][None,:],  torch.ones(size=(
                    ref_data['ss'].shape[0], Length),device=self.device)],
                                    dim=1),

                'com_idx': new_com_idx

            }

            fixed_mask= ~torch.isin(new_com_idx, desgin_comidx)
            fixed_mask=fixed_mask.to(self.device)

            self.Proflow.set_device(self.device)
            new_batch['fixed_mask']=fixed_mask

            if hotspot:
                center_of_mass, centered_atoms14=self.compute_center_of_mass(hotspot, new_batch['chain_idx'][0], new_batch['res_idx'][0], new_batch['atoms14'][0])
                new_batch['atoms14']=centered_atoms14.unsqueeze(0)
                noisy_batch = self.Proflow.corrupt_batch_binder(new_batch, 'fp32', fixed_mask,design_num,t=0,design=True ,path=design_path ,hotspot=True )
            else:

                noisy_batch = self.Proflow.corrupt_batch_binder(new_batch, 'fp32', fixed_mask,design_num,t=0,design=True ,path=design_path ,hotspot=False )


            samples = self.Proflow.hybrid_binder_sample(
                self._model,
                noisy_batch,
                num_steps=1000,

             )
            X=samples[0]
            C = samples[1]
            S = samples[2]
            BF = samples[3]


            p = Protein.from_XCSB(X, C, S, BF)
            p.to_PDB(folder_path
            +design_name+'_'+str(design_num)+'_design.pdb')



    def parse_hotspot(self,hotspot, chain_idx):
        """
        解析hotspot列表，返回对应的链索引和残基索引的元组列表
        """
        # 获取唯一的链索引
        unique_chain_indices = sorted(set(chain_idx.cpu().numpy().tolist()))

        # 构建链字母到实际索引的映射，只映射实际存在的链索引
        # 构建链字母到实际索引的映射
        chain_map = {chr(ord('A') + int(idx) - 1): idx for idx in unique_chain_indices}

        parsed_hotspots = []
        for hs in hotspot:
            chain = hs[0]
            res = int(hs[1:])
            parsed_hotspots.append((chain_map[chain], res))
        return parsed_hotspots

    def compute_center_of_mass(self,hotspot, chain_idx, res_idx, atoms14):
        """
        计算指定hotspot位置的Ca原子的重心，并用其中心化所有原子坐标
        """
        parsed_hotspots = self.parse_hotspot(hotspot, chain_idx)

        selected_atoms = []
        for chain, res in parsed_hotspots:
            mask = (chain_idx == chain) & (res_idx == res)
            selected_atoms.append(atoms14[mask, 1, :])  # 提取Ca原子的坐标

        if len(selected_atoms) == 0:
            raise ValueError("No atoms found for the given hotspots.")

        # 合并所有选定的原子
        selected_atoms = torch.cat(selected_atoms, dim=0)

        # 计算重心
        center_of_mass = selected_atoms.mean(dim=0)

        # 使用重心中心化所有的原子坐标
        centered_atoms14 = atoms14 - center_of_mass

        return center_of_mass, centered_atoms14





    def make_fixed_mask(self,input_str):
        # 初始化mask列表
        mask = []

        # 分割输入字符串为各个区间
        intervals = re.split(r',\s*', input_str)

        # 处理每个区间
        for interval in intervals:
            if re.match(r'[A-Za-z]', interval):
                # 处理保留区间
                match = re.search(r'(\d+)-(\d+)', interval)
                start, end = map(int, match.groups())
                length = end - start + 1
                mask.extend([1] * length)
            else:
                # 处理随机区间
                start, end = map(int, interval.split('-'))
                length = random.randint(start, end)
                mask.extend([0] * length)

        # 转换为Tensor
        mask_tensor = torch.tensor(mask, dtype=torch.int)

        return mask_tensor


    def create_mask(self,L, indices):
        # 初始化一个长度为 L 的列表，所有元素为 0
        mask = [0] * L

        # 根据提供的索引列表，将相应的元素设置为 1
        for index in indices:
            if 0 <= index < L:  # 确保索引在列表长度范围内
                mask[index] = 1

        return mask
    # 解析并处理输入字符串
    def process_input(self,input_str, pdb_dict):
        intervals = re.split(r',\s*', input_str)
        all_positions = []
        # 初始化mask列表
        mask = []
        aatype=[]
        indices_mask=np.zeros_like(pdb_dict['modeled_idx'])

        for interval in intervals:
            if re.match(r'[A-Za-z]', interval):
                # 处理特定链上的残基区间

                chain_char, start, end = re.findall(r'([A-Za-z])(\d+)-(\d+)', interval)[0]
                start, end = int(start), int(end)
                chain_int = du.chain_str_to_int(chain_char)

                # 从pdb_dict中提取相应的原子坐标
                indices = np.where((pdb_dict['chain_index'] == chain_int) &
                                   (pdb_dict['residue_index'] >= start) &
                                   (pdb_dict['residue_index'] <= end))[0]
                # 使用np.take而不是直接索引，以避免TypeError
                positions = np.take(pdb_dict['atom_positions'], indices, axis=0)
                all_positions.append(positions)
                indices_mask[indices]=1
                seqs_motif=np.take(pdb_dict['aatype'], indices, axis=0)
                aatype.append(seqs_motif)

                length = end - start + 1
                mask.extend([1] * length)
            else:
                # 处理随机采样区间

                length = int(interval)
                # 生成随机坐标，假设每个残基有4个原子，每个原子有3个坐标维度
                random_positions = np.random.rand(length, 37, 3)
                all_positions.append(random_positions)
                aatype.append(np.zeros(length))

                mask.extend([0] * length)
        # 转换为Tensor
        mask_tensor = torch.tensor(mask, dtype=torch.int)

        #indices_mask=create_mask(L=pdb_dict['residue_index'].shape[0],indices=indices_mask)
        return np.concatenate(all_positions,axis=0),mask_tensor,np.concatenate(aatype,axis=0),indices_mask

    def test_process_input(self):
        str='E400-510/31,A24-42,A24-42,A64-82,4'
        ref_pdb=''
        ref_data = du.read_pkl(ref_pdb)

@hydra.main(version_base=None, config_path="../configs", config_name="inference_binder")
def main(cfg):
    # make_fixed_mask()
    # 使用cfg对象


    proflow = Proflow(cfg)
    a = 60  # 起始值
    b = 1000  # 结束值，不包括在内
    n = 20  # 间隔
    sequence = list(range(a, b, n))
    sample_length=sequence
    # proflow.sample_motif()
    # for i in range(50):
    #     proflow.sample_binder(Target=2, design_num=i)

    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    folder_path = os.path.join('./output', 'sampling_runs')
    if not os.path.exists(folder_path):
        os.makedirs(folder_path)
        
    param_file = os.path.join(folder_path, f'sampling_params_{timestamp}.txt')
    with open(param_file, 'w') as f:
        f.write(f"Sampling Parameters:\n")
        f.write(f"Timestamp: {timestamp}\n")
        f.write(f"Target: [1,2]\n")
        f.write(f"Length: random(50-200)\n")
        f.write(f"Hotspot Residues: []\n")
        f.write(f"Fixed by Chain: [16]\n")
        f.write(f"Number of Samples: 300\n")

    for i in range(300):
        # proflow.sample_binder_withside_randomlen(Target=2, design_num=i,min_length=15)
        # proflow.sample_binder_withside(Target=2, design_num=i)

        # length=random.randint(50,150)
        # proflow.sample_binder_bylength_reference(Target=[2], design_num=i, Length=length,fixed_com_idx=[1])

        # for short reference
        # proflow.sample_binder_bylength(Target=[2], design_num=i, Length=length)
        length = random.randint(90, 200)
        proflow.sample_binder_bylength_hotspot(Target=[1,2], design_num=i, Length=length,hotspot=['P81','P83','P91' ],fixed_by_chain=[16])  #

    # for L in [150]:
    # for i in range(100):
    #     L = random.randint(60, 200)
    #     proflow.sample_binder_reference_chains(target_com_idx=3, reference_chains=[1,5],design_num=i,Length=L)


if __name__ == '__main__':
#     import re



    main()
