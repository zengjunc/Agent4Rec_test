# 导入所需的库
import random as rd  # 用于随机采样
import collections  # 提供 defaultdict，用于处理用户-物品映射
from types import new_class  # 用于动态创建类（此代码未使用，可能是遗留导入）
import numpy as np  # 用于数值运算和数组处理
import scipy.sparse as sp  # 用于稀疏矩阵操作（如图的邻接矩阵）
from scipy.sparse import csr_matrix  # 用于压缩稀疏行矩阵格式
from parse import parse_args  # 自定义函数，用于解析命令行参数
import time  # 用于测量执行时间
import torch  # PyTorch，用于张量操作和GPU支持
from copy import deepcopy  # 用于深拷贝对象（此代码未使用）
from tqdm import tqdm  # 用于显示进度条（此代码未使用）
import matplotlib.pyplot as plt  # 用于绘图（此代码未使用）
import pandas as pd  # 用于数据处理（此代码未使用）
from torch.utils.data import Dataset, DataLoader  # PyTorch工具，用于自定义数据集和批量加载
from reckit import randint_choice  # 自定义工具，用于带排除条件的随机整数采样
import os  # 用于文件系统操作


# 辅助函数：从文件中加载数据，生成用户-物品交互字典
def helper_load(filename):
    user_dict_list = {}  # 字典，存储用户到物品的映射：{用户ID: [物品ID1, 物品ID2, ...]}
    item_dict = set()  # 集合，存储唯一的物品ID

    with open(filename) as f:  # 打开指定文件
        for line in f.readlines():  # 逐行读取
            line = line.strip('\n').split(' ')  # 去除换行符并按空格分割
            if len(line) == 0:  # 跳过空行
                continue
            line = [int(i) for i in line]  # 将字符串转换为整数
            user = line[0]  # 第一个元素为用户ID
            items = line[1:]  # 剩余元素为物品ID
            item_dict.update(items)  # 将物品添加到唯一物品集合
            if len(items) == 0:  # 如果用户没有物品交互，跳过
                continue
            user_dict_list[user] = items  # 将用户ID映射到物品ID列表

    return user_dict_list, item_dict  # 返回用户-物品字典和物品集合


# 辅助函数：加载训练数据，并为LightGCN生成额外数据结构
def helper_load_train(filename):
    user_dict_list = {}  # 字典，存储用户到物品的映射
    item_dict = set()  # 集合，存储唯一物品ID
    item_dict_list = {}  # 字典，存储物品到用户的映射
    trainUser, trainItem = [], []  # 列表，存储LightGCN的用户-物品交互对

    with open(filename) as f:  # 打开训练文件
        for line in f.readlines():  # 逐行读取
            line = line.strip('\n').split(' ')  # 去除换行符并按空格分割
            if len(line) == 0:  # 跳过空行
                continue
            line = [int(i) for i in line]  # 将字符串转换为整数
            user = line[0]  # 第一个元素为用户ID
            items = line[1:]  # 剩余元素为物品ID
            item_dict.update(items)  # 将物品添加到唯一物品集合
            # 为LightGCN生成交互对
            trainUser.extend([user] * len(items))  # 为每个物品重复用户ID
            trainItem.extend(items)  # 将物品添加到交互列表
            if len(items) == 0:  # 如果用户没有物品交互，跳过
                continue
            user_dict_list[user] = items  # 将用户ID映射到物品ID列表

            # 构建物品到用户的映射
            for item in items:
                if item in item_dict_list.keys():
                    item_dict_list[item].append(user)  # 为已有物品添加用户
                else:
                    item_dict_list[item] = [user]  # 初始化新物品并添加用户

    return user_dict_list, item_dict, item_dict_list, trainUser, trainItem
    # 返回：用户-物品字典、物品集合、物品-用户字典、用户交互列表、物品交互列表


# Data类：管理数据集的加载、预处理和数据加载器创建
class Data:
    
    def __init__(self, args):
        # 初始化训练、验证和测试数据的文件路径
        self.path = args.data_path + args.dataset + "/full_data/"  # 完整数据集路径
        # self.path = args.data_path + args.dataset + "/new_data/"  # 完整数据集路径
        # self.path = args.data_path + args.dataset + '/sq_data/'  # 序列推荐数据集路径
        self.tmppath = args.data_path + args.dataset + '/cf_data/'  # 数据集基本路径
        self.small_path = args.data_path + args.dataset + ".mid" + "/"  # 小数据集路径

        self.train_file = self.path + 'train.txt'  # 训练文件路径
        self.valid_file = self.path + 'valid.txt'  # 验证文件路径
        self.test_file = self.path + 'test.txt'  # 测试文件路径

        # 如果启用 nodrop 参数，设置无丢弃训练文件路径
        if args.nodrop:
            self.train_nodrop_file = self.path + 'train_nodrop.txt'
        self.nodrop = args.nodrop  # 是否使用无丢弃数据

        self.candidate = args.candidate  # 是否使用候选负样本
        if args.candidate:
            self.test_neg_file = self.path + 'test_neg.txt'  # 负样本测试文件路径
        self.batch_size = args.batch_size  # 批量大小
        self.neg_sample = args.neg_sample  # 负采样数量
        self.IPStype = args.IPStype  # 倾向评分类型（如IPS方法）
        self.device = torch.device(args.cuda)  # 设备（CPU或GPU）
        self.modeltype = args.modeltype  # 模型类型

        # 初始化最大用户和物品流行度
        self.user_pop_max = 0
        self.item_pop_max = 0
        self.infonce = args.infonce  # 是否使用InfoNCE损失
        self.num_workers = args.num_workers  # DataLoader的线程数
        self.dataset = args.dataset  # 数据集名称

        # 初始化用户和物品总数及交互计数
        self.n_users, self.n_items, self.n_observations = 0, 0, 0
        self.users = []  # 用户ID列表
        self.items = []  # 物品ID列表
        self.population_list = []  # 物品流行度列表
        self.weights = []  # 权重列表（用于IPS等方法）

        # 用户-物品交互字典，格式：{用户ID: [物品ID1, 物品ID2, ...]}
        self.train_user_list = collections.defaultdict(list)  # 训练集用户-物品映射
        self.valid_user_list = collections.defaultdict(list)  # 验证集用户-物品映射
        # 根据数据集类型（tencent_synthetic 或 kuairec_ood），初始化不同的测试集
        if self.dataset == "tencent_synthetic" or self.dataset == "kuairec_ood":
            self.test_ood_user_list_1 = collections.defaultdict(list)  # 测试集1（分布外）
            self.test_ood_user_list_2 = collections.defaultdict(list)  # 测试集2（分布外）
            self.test_ood_user_list_3 = collections.defaultdict(list)  # 测试集3（分布外）
        else:
            self.test_user_list = collections.defaultdict(list)  # 普通测试集用户-物品映射

        # 用于早停机制的跟踪变量
        self.best_valid_recall = -np.inf  # 最佳验证召回率
        self.best_valid_epoch, self.patience = 0, 0  # 最佳验证轮次和耐心值

        self.train_item_list = collections.defaultdict(list)  # 训练集物品-用户映射
        self.Graph = None  # 图结构的邻接矩阵（用于LightGCN）
        self.trainUser, self.trainItem, self.UserItemNet = [], [], []  # 交互用户、物品和用户-物品网络
        self.n_interactions = 0  # 总交互数
        # 根据数据集类型初始化测试集物品列表
        if self.dataset == "tencent_synthetic" or self.dataset == "kuairec_ood":
            self.test_ood_item_list_1 = []
            self.test_ood_item_list_2 = []
            self.test_ood_item_list_3 = []
        else:
            self.test_item_list = []

        # 数据加载器相关变量
        self.train_data = None  # 训练数据集
        self.train_loader = None  # 训练数据加载器

        self.load_data()  # 加载数据
        self.add_special_model_attr(args)  # 添加模型特定属性
        self.get_dataloader()  # 创建数据加载器

    # 占位函数：用于添加特定模型的属性（子类可重写）
    def add_special_model_attr(self, args):
        pass

    # 加载数据并初始化相关属性
    # def load_data(self):
    #     # 加载训练数据
    #     self.train_user_list, train_item, self.train_item_list, self.trainUser, self.trainItem = helper_load_train(
    #         self.train_file)
    #     # 加载验证数据
    #     self.valid_user_list, valid_item = helper_load(self.valid_file)
    #     # 加载测试数据
    #     self.test_user_list, self.test_item_list = helper_load(self.test_file)

    #     # 如果启用无丢弃选项，加载无丢弃训练数据
    #     if self.nodrop:
    #         self.train_nodrop_user_list, self.train_nodrop_item_list = helper_load(self.train_nodrop_file)

    #     # 如果使用候选负样本，加载负样本测试数据
    #     if self.candidate:
    #         self.test_neg_user_list, self.test_neg_item_list = helper_load(self.test_neg_file)
    #     else:
    #         self.test_neg_user_list, self.test_neg_item_list = None, None
    #     self.pop_dict_list = []  # 流行度字典列表（未使用）

    #     # 合并训练、验证和测试的物品集合
    #     temp_lst = [train_item, valid_item, self.test_item_list]
    #     self.users = list(set(self.train_user_list.keys()))  # 获取唯一用户ID列表
    #     self.items = list(set().union(*temp_lst))  # 合并所有物品ID并去重
    #     self.items.sort()  # 对物品ID排序
    #     self.n_users = len(self.users)  # 用户总数
    #     self.n_items = len(self.items)  # 物品总数

    #     print("n_users: ", self.n_users)  # 打印用户数量
    #     print("n_items: ", self.n_items)  # 打印物品数量

    #     # 计算交互总数
    #     for i in range(self.n_users):
    #         self.n_observations += len(self.train_user_list[i])  # 训练集交互数
    #         self.n_interactions += len(self.train_user_list[i])  # 总交互数（包含训练）
    #         if i in self.valid_user_list.keys():
    #             self.n_interactions += len(self.valid_user_list[i])  # 验证集交互数
    #         # 根据数据集类型，添加测试集交互数
    #         if self.dataset == "tencent_synthetic" or self.dataset == "kuairec_ood":
    #             if i in self.test_ood_user_list_1.keys():
    #                 self.n_interactions += len(self.test_ood_user_list_1[i])
    #             if i in self.test_ood_user_list_2.keys():
    #                 self.n_interactions += len(self.test_ood_user_list_2[i])
    #             if i in self.test_ood_user_list_3.keys():
    #                 self.n_interactions += len(self.test_ood_user_list_3[i])
    #         else:
    #             if i in self.test_user_list.keys():
    #                 self.n_interactions += len(self.test_user_list[i])

    #     # 计算物品流行度
    #     pop_dict = {}
    #     for item, users in self.train_item_list.items():
    #         pop_dict[item] = len(users) + 1  # 物品流行度=交互用户数+1（避免零值）
    #     for item in range(0, self.n_items):
    #         if item not in pop_dict.keys():
    #             pop_dict[item] = 1  # 未交互物品流行度设为1
    #         self.population_list.append(pop_dict[item])  # 存储物品流行度

    #     # 计算用户和物品的流行度字典
    #     pop_user = {key: len(value) for key, value in self.train_user_list.items()}  # 用户交互物品数
    #     pop_item = {key: len(value) for key, value in self.train_item_list.items()}  # 物品交互用户数
    #     self.pop_item = pop_item
    #     self.pop_user = pop_user
    #     # 获取唯一的流行度值并排序
    #     sorted_pop_user = list(set(list(pop_user.values())))
    #     sorted_pop_item = list(set(list(pop_item.values())))
    #     sorted_pop_user.sort()
    #     sorted_pop_item.sort()
    #     self.n_user_pop = len(sorted_pop_user)  # 唯一用户流行度数量
    #     self.n_item_pop = len(sorted_pop_item)  # 唯一物品流行度数量,这个是干什么用的

    #     # 创建流行度索引映射
    #     user_idx = {item: i for i, item in enumerate(sorted_pop_user)}  # 用户流行度到索引的映射
    #     item_idx = {item: i for i, item in enumerate(sorted_pop_item)}  # 物品流行度到索引的映射

    #     # 初始化用户和物品的流行度索引数组
    #     self.user_pop_idx = np.zeros(self.n_users, dtype=int)  # 用户流行度索引
    #     self.item_pop_idx = np.zeros(self.n_items, dtype=int)  # 物品流行度索引
    #     # 将稀疏流行度转换为密集索引，存储的是流行度的索引
    #     for key, value in pop_user.items():
    #         self.user_pop_idx[key] = user_idx[value]
    #     for key, value in pop_item.items():
    #         self.item_pop_idx[key] = item_idx[value]

    #     # 获取最大流行度索引
    #     self.user_pop_max = max(self.user_pop_idx)
    #     self.item_pop_max = max(self.item_pop_idx)

    #     self.weights = self.get_weight()  # 计算权重（用于IPS等方法）
    #     self.weight_dict = {i: self.weights[i] for i in range(len(self.weights))}  # 权重字典
    #     self.sorted_weight = sorted(self.weight_dict.items(), key=lambda x: x[1])  # 按权重排序

    #     self.sample_items = np.array(self.items, dtype=int)  # 物品ID数组，用于采样

    def load_data(self):
        # 加载训练数据
        self.train_user_list, train_item, self.train_item_list, self.trainUser, self.trainItem = helper_load_train(
            self.train_file)
        # 加载验证数据
        self.valid_user_list, valid_item = helper_load(self.valid_file)
        # 加载测试数据
        self.test_user_list, self.test_item_list = helper_load(self.test_file)

        # 如果启用无丢弃选项，加载无丢弃训练数据
        if self.nodrop:
            self.train_nodrop_user_list, self.train_nodrop_item_list = helper_load(self.train_nodrop_file)

        # 如果使用候选负样本，加载负样本测试数据
        if self.candidate:
            self.test_neg_user_list, self.test_neg_item_list = helper_load(self.test_neg_file)
        else:
            self.test_neg_user_list, self.test_neg_item_list = None, None
        self.pop_dict_list = []  # 流行度字典列表（未使用）

        # 合并训练、验证和测试的物品集合
        temp_lst = [train_item, valid_item, self.test_item_list]
        self.users = list(set(self.train_user_list.keys()))  # 获取唯一用户ID列表
        self.items = list(set().union(*temp_lst))  # 合并所有物品ID并去重
        self.items.sort()  # 对物品ID排序
        self.n_users = len(self.users)  # 用户总数
        self.n_items = len(self.items)  # 物品总数

        print("n_users: ", self.n_users)  # 打印用户数量
        print("n_items: ", self.n_items)  # 打印物品数量

        # 构建原始 ID 到内部 ID 的映射
        self.user2id = {user: idx for idx, user in enumerate(self.users)}
        self.item2id = {item: idx for idx, item in enumerate(self.items)}
        self.id2item = {idx: item for idx, item in enumerate(self.items)} 
        self.id2user = {idx: user for idx, user in enumerate(self.users)}

        self.trainUser = np.array([self.user2id[user] for user in self.trainUser])
        self.trainItem = np.array([self.item2id[item] for item in self.trainItem])

        # 转换训练、验证、测试集
        self.train_user_list = {
            self.user2id[raw_user]: [self.item2id[i] for i in item_list]
            for raw_user, item_list in self.train_user_list.items()
        }

        self.valid_user_list = {
            self.user2id[raw_user]: [self.item2id[i] for i in item_list]
            for raw_user, item_list in self.valid_user_list.items()
        }

        self.test_user_list = {
            self.user2id[raw_user]: [self.item2id[i] for i in item_list]
            for raw_user, item_list in self.test_user_list.items()
        }

        # 计算交互总数
        self.n_observations = 0
        self.n_interactions = 0
        for i in range(self.n_users):
            # 这里的 i 是原始用户ID，不是内部ID
            # 但 self.train_user_list 的 key 是原始用户ID
            if i in self.train_user_list:
                self.n_observations += len(self.train_user_list[i])
                self.n_interactions += len(self.train_user_list[i])
            if i in self.valid_user_list:
                self.n_interactions += len(self.valid_user_list[i])
            # 根据数据集类型，添加测试集交互数
            if self.dataset == "tencent_synthetic" or self.dataset == "kuairec_ood":
                if hasattr(self, 'test_ood_user_list_1') and i in self.test_ood_user_list_1:
                    self.n_interactions += len(self.test_ood_user_list_1[i])
                if hasattr(self, 'test_ood_user_list_2') and i in self.test_ood_user_list_2:
                    self.n_interactions += len(self.test_ood_user_list_2[i])
                if hasattr(self, 'test_ood_user_list_3') and i in self.test_ood_user_list_3:
                    self.n_interactions += len(self.test_ood_user_list_3[i])
            else:
                if i in self.test_user_list:
                    self.n_interactions += len(self.test_user_list[i])

        # 计算物品流行度
        pop_dict = {}
        for item, users in self.train_item_list.items():
            pop_dict[item] = len(users) + 1  # 物品流行度=交互用户数+1（避免零值）

        # 填充未在训练集中出现的物品
        for item in self.items:  # 遍历所有物品（原始ID）
            if item not in pop_dict:
                pop_dict[item] = 1
            self.population_list.append(pop_dict[item])  # 存储物品流行度

        # 计算用户和物品的流行度字典
        pop_user = {key: len(value) for key, value in self.train_user_list.items()}  # 用户交互物品数
        pop_item = {key: len(value) for key, value in self.train_item_list.items()}  # 物品交互用户数
        self.pop_item = pop_item
        self.pop_user = pop_user

        # 获取唯一的流行度值并排序
        sorted_pop_user = sorted(set(pop_user.values()))
        sorted_pop_item = sorted(set(pop_item.values()))
        self.n_user_pop = len(sorted_pop_user)  # 唯一用户流行度数量
        self.n_item_pop = len(sorted_pop_item)  # 唯一物品流行度数量

        # 创建流行度值到等级的映射（用于分桶）
        user_pop_idx_map = {pop_val: rank for rank, pop_val in enumerate(sorted_pop_user)}
        item_pop_idx_map = {pop_val: rank for rank, pop_val in enumerate(sorted_pop_item)}

        # 初始化用户和物品的流行度索引数组（用内部ID索引）
        self.user_pop_idx = np.zeros(self.n_users, dtype=int)  # 用户流行度索引
        self.item_pop_idx = np.zeros(self.n_items, dtype=int)  # 物品流行度索引

        # 使用内部ID填充 user_pop_idx
        for raw_user_id, pop_count in pop_user.items():
            if raw_user_id in self.user2id:
                internal_user_id = self.user2id[raw_user_id]
                self.user_pop_idx[internal_user_id] = user_pop_idx_map[pop_count]

        # 使用内部ID填充 item_pop_idx
        for raw_item_id, pop_count in pop_item.items():
            if raw_item_id in self.item2id:
                internal_item_id = self.item2id[raw_item_id]
                self.item_pop_idx[internal_item_id] = item_pop_idx_map[pop_count]

        # 获取最大流行度索引
        self.user_pop_max = self.user_pop_idx.max() if self.n_users > 0 else 0
        self.item_pop_max = self.item_pop_idx.max() if self.n_items > 0 else 0

        self.weights = self.get_weight()  # 计算权重（用于IPS等方法）
        self.weight_dict = {i: self.weights[i] for i in range(len(self.weights))}  # 权重字典
        self.sorted_weight = sorted(self.weight_dict.items(), key=lambda x: x[1])  # 按权重排序

        self.sample_items = np.array([self.item2id[item] for item in self.items], dtype=int)  # 内部ID数组，用于采样

    # 创建训练数据加载器
    def get_dataloader(self):
        # 初始化训练数据集
        self.train_data = TrainDataset(self.modeltype, self.users, self.train_user_list, self.user_pop_idx, 
                                       self.item_pop_idx, self.neg_sample, self.n_observations, self.n_items, 
                                       self.sample_items, self.weights, self.infonce, self.items)
        # 创建DataLoader，设置批量大小、是否打乱、线程数等
        self.train_loader = DataLoader(self.train_data, batch_size=self.batch_size, shuffle=True, 
                                      num_workers=self.num_workers, drop_last=True)

    # 计算权重（用于倾向评分，如IPS），用于防止过度推荐热门产品
    def get_weight(self):
        if 's' in self.IPStype:  # 如果IPStype包含's'，进行简单归一化
            pop = self.population_list
            pop = np.clip(pop, 1, max(pop))  # 限制流行度在[1, max(pop)]
            pop = pop / max(pop)  # 归一化到[0,1]
            return pop

        # 默认权重计算：基于逆流行度
        pop = self.population_list
        pop = np.clip(pop, 1, max(pop))  # 限制流行度
        pop = pop / np.linalg.norm(pop, ord=np.inf)  # 归一化（除以最大值）
        pop = 1 / pop  # 取逆，流行度越高的物品权重越低

        if 'c' in self.IPStype:  # 如果IPStype包含'c'，限制权重上限
            pop = np.clip(pop, 1, np.median(pop))
        if 'n' in self.IPStype:  # 如果IPStype包含'n'，再次归一化
            pop = pop / np.linalg.norm(pop, ord=np.inf)

        return pop

    # 将稀疏矩阵转换为PyTorch稀疏张量
    def _convert_sp_mat_to_sp_tensor(self, X):
        coo = X.tocoo().astype(np.float32)  # 转换为COO格式
        row = torch.Tensor(coo.row).long()  # 行索引
        col = torch.Tensor(coo.col).long()  # 列索引
        index = torch.stack([row, col])  # 索引张量
        data = torch.FloatTensor(coo.data)  # 数据值
        return torch.sparse.FloatTensor(index, data, torch.Size(coo.shape))  # 创建稀疏张量

    # 创建用户-物品交互的图邻接矩阵（用于LightGCN）
    def getSparseGraph(self):
        if self.Graph is None:  # 如果图未初始化
            try:
                # 尝试加载预处理的邻接矩阵
                pre_adj_mat = sp.load_npz(self.path + '/s_pre_adj_mat.npz')
                print("完成加载邻接矩阵")
                norm_adj = pre_adj_mat
            except:
                # 如果没有预处理矩阵，生成新的邻接矩阵
                print("生成邻接矩阵")
                s = time.time()  # 记录开始时间
                # 初始化稀疏邻接矩阵（用户数+物品数，包含用户-物品和物品-用户边）
                adj_mat = sp.dok_matrix((self.n_users + self.n_items, self.n_users + self.n_items), dtype=np.float32)
                adj_mat = adj_mat.tolil()  # 转换为LIL格式，便于修改
                self.trainItem = np.array(self.trainItem)  # 转换为NumPy数组
                self.trainUser = np.array(self.trainUser)  # 转换为NumPy数组
                # 创建用户-物品交互矩阵
                self.UserItemNet = csr_matrix((np.ones(len(self.trainUser)), (self.trainUser, self.trainItem)),
                                              shape=(self.n_users, self.n_items))
                R = self.UserItemNet.tolil()  # 转换为LIL格式
                adj_mat[:self.n_users, self.n_users:] = R  # 设置用户到物品的边
                adj_mat[self.n_users:, :self.n_users] = R.T  # 设置物品到用户的边
                adj_mat = adj_mat.tocsr()  # 转换为CSR格式
                sp.save_npz(self.path + '/adj_mat.npz', adj_mat)  # 保存原始邻接矩阵
                print("成功保存邻接矩阵...")

                adj_mat = adj_mat.todok()  # 转换为DOK格式
                rowsum = np.array(adj_mat.sum(axis=1))  # 计算每行和（度数）
                d_inv = np.power(rowsum, -0.5).flatten()  # 计算度数的-0.5次方（归一化）
                d_inv[np.isinf(d_inv)] = 0.  # 处理无穷值
                d_mat = sp.diags(d_inv)  # 创建对角矩阵

                # 归一化邻接矩阵：D^(-0.5) * A * D^(-0.5)
                norm_adj = d_mat.dot(adj_mat)
                norm_adj = norm_adj.dot(d_mat)
                norm_adj = norm_adj.tocsr()  # 转换为CSR格式
                end = time.time()
                print(f"耗时 {end - s}秒，保存归一化矩阵...")
                sp.save_npz(self.path + '/s_pre_adj_mat.npz', norm_adj)  # 保存归一化矩阵
            self.Graph = self._convert_sp_mat_to_sp_tensor(norm_adj)  # 转换为PyTorch稀疏张量
            self.Graph = self.Graph.coalesce().cuda(self.device)  # 合并重复项并移动到GPU

        return self.Graph

    # 获取不可作为候选的物品（负样本）
    def get_not_candidate(self):
        if self.candidate:
            not_candidate_dict = {}  # 存储不可作为候选的物品字典
            with open('data/' + self.dataset + '/not_candidate.txt', 'r') as f:
                for line in f.readlines():
                    line = line.strip('\n').split(' ')  # 去除换行符并按空格分割
                    if len(line) == 0:  # 跳过空行
                        continue
                    line = [int(i) for i in line]  # 转换为整数
                    user = line[0]  # 用户ID
                    items = line[1:]  # 不可作为候选的物品ID
                    not_candidate_dict[user] = items  # 存储映射
            return not_candidate_dict
        else:
            return None


# 自定义训练数据集类，继承PyTorch的Dataset
class TrainDataset(torch.utils.data.Dataset):

    def __init__(self, modeltype, users, train_user_list, user_pop_idx, item_pop_idx, neg_sample,
                 n_observations, n_items, sample_items, weights, infonce, items):
        self.modeltype = modeltype  # 模型类型
        self.users = users  # 用户ID列表
        self.train_user_list = train_user_list  # 训练集用户-物品映射
        self.user_pop_idx = user_pop_idx  # 用户流行度索引
        self.item_pop_idx = item_pop_idx  # 物品流行度索引
        self.neg_sample = neg_sample  # 负采样数量
        self.n_observations = n_observations  # 交互总数
        self.n_items = n_items  # 物品总数
        self.sample_items = sample_items  # 可采样物品数组
        self.weights = weights  # 权重数组
        self.infonce = infonce  # 是否使用InfoNCE损失
        self.items = items  # 物品ID列表

    # 获取单个数据样本
    def __getitem__(self, index):
        index = index % len(self.users)  # 循环索引，防止越界
        user = self.users[index]  # 获取用户ID
        if self.train_user_list[user] == []:  # 如果用户没有交互
            pos_item = 0  # 正样本设为0
        else:
            pos_item = rd.choice(self.train_user_list[user])  # 随机选择一个正样本物品

        user_pop = self.user_pop_idx[user]  # 用户流行度索引
        pos_item_pop = self.item_pop_idx[pos_item]  # 正样本物品流行度索引
        pos_weight = self.weights[pos_item]  # 正样本物品权重

        # 根据InfoNCE和负采样设置返回数据
        if self.infonce == 1 and self.neg_sample == -1:
            return user, pos_item, user_pop, pos_item_pop, pos_weight  # 仅返回正样本信息
        elif self.infonce == 1 and self.neg_sample != -1:
            # 随机选择负样本（排除用户已交互的物品）
            neg_items = randint_choice(self.n_items, size=self.neg_sample, exclusion=self.train_user_list[user])
            neg_items_pop = self.item_pop_idx[neg_items]  # 负样本物品流行度索引
            return user, pos_item, user_pop, pos_item_pop, pos_weight, torch.tensor(neg_items).long(), neg_items_pop
        else:
            # 随机选择一个负样本
            while True:
                idx = rd.randint(0, self.n_items - 1)
                neg_item = self.items[idx]
                if neg_item not in self.train_user_list[user]:  # 确保负样本未被用户交互
                    break
            neg_item_pop = self.item_pop_idx[neg_item]  # 负样本流行度索引
            return user, pos_item, user_pop, pos_item_pop, pos_weight, neg_item, neg_item_pop

    # 返回数据集大小
    def __len__(self):
        return self.n_observations  # 返回交互总数