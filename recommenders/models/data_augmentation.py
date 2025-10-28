# import random
# import numpy as np

# class Crop:
#     def __init__(self, tao=0.2):
#         self.tao = tao

#     def __call__(self, sequence):
#         seq_len = len([x for x in sequence if x != 0])  # Count non-padding items
#         if seq_len <= 1:
#             return ([sequence[-1]] if seq_len > 0 else [0], [sequence[-1]] if seq_len > 0 else [0]), None
#         crop_len = max(1, int(seq_len * self.tao))
#         start = random.randint(0, seq_len - crop_len)
#         cropped = sequence[start:start + crop_len]
#         return (cropped, sequence), None

# class Mask:
#     def __init__(self, gamma=0.7):
#         self.gamma = gamma

#     def __call__(self, seq):
#         seq_len = len(seq)
#         mask_len = max(1, int(seq_len * self.gamma))
#         masked_indices = random.sample(range(seq_len), mask_len)
#         masked_seq = seq.copy()
#         for idx in masked_indices:
#             masked_seq[idx] = 0
#         return masked_seq, 1

# class Reorder:
#     def __init__(self, beta=0.2):
#         self.beta = beta

#     def __call__(self, seq):
#         seq_len = len(seq)
#         reorder_len = max(1, int(seq_len * self.beta))
#         start = random.randint(0, seq_len - reorder_len)
#         segment = seq[start:start + reorder_len]
#         random.shuffle(segment)
#         reordered_seq = seq[:start] + segment + seq[start + reorder_len:]
#         return reordered_seq, 2

# class Pooling:
#     def __init__(self, cmp_ids, omega=0.5):
#         self.cmp_ids = cmp_ids
#         self.omega = omega

#     def __call__(self, seq):
#         seq_len = len(seq)
#         pool_len = max(1, int(seq_len * self.omega))
#         pooled_seq = seq.copy()
#         start = random.randint(0, seq_len - pool_len)
#         for i in range(start, start + pool_len):
#             pooled_seq[i] = self.cmp_ids
#         return (pooled_seq, seq), 3

# class Random:
#     def __init__(self, args, tao=0.2, gamma=0.7, beta=0.2, omega=0.5):
#         self.augmentations = [
#             Crop(tao=tao),
#             Mask(gamma=gamma),
#             Reorder(beta=beta),
#             Pooling(cmp_ids=args.compress_id, omega=omega)
#         ]
#         self.n_views = args.n_views

#     def __call__(self, seq):
#         selected_augs = random.sample(self.augmentations, self.n_views)
#         aug_ids, aug_types = [], []
#         for aug in selected_augs:
#             result, aug_type = aug(seq)
#             aug_ids.append(result)
#             aug_types.append(aug_type)
#         # print("Total augmentation numbers: ", len(aug_ids))
#         return aug_ids, aug_types

import random
import copy

class Crop:
    def __init__(self, tao=0.2):
        self.tao = tao

    def __call__(self, sequence):
        seq_len = len([x for x in sequence if x != 0])  # Count non-padding items
        if seq_len <= 1:
            return ([sequence[-1]] if seq_len > 0 else [0], [sequence[-1]] if seq_len > 0 else [0]), 0
        crop_len = max(1, int(seq_len * self.tao))
        start = random.randint(0, seq_len - crop_len)
        cropped = sequence[start:start + crop_len]
        return (cropped, sequence), 0  # 返回 aug_type = 0

class Mask:
    def __init__(self, gamma=0.7):
        self.gamma = gamma

    def __call__(self, seq):
        seq_len = len(seq)
        mask_len = max(1, int(seq_len * self.gamma))
        masked_indices = random.sample(range(seq_len), mask_len)
        masked_seq = seq.copy()
        for idx in masked_indices:
            masked_seq[idx] = 0
        return masked_seq, 1  # 返回 aug_type = 1

class Reorder:
    def __init__(self, beta=0.2):
        self.beta = beta

    def __call__(self, seq):
        seq_len = len(seq)
        reorder_len = max(1, int(seq_len * self.beta))
        start = random.randint(0, seq_len - reorder_len)
        segment = seq[start:start + reorder_len]
        random.shuffle(segment)
        reordered_seq = seq[:start] + segment + seq[start + reorder_len:]
        return reordered_seq, 2  # 返回 aug_type = 2

class Pooling:
    def __init__(self, cmp_ids, omega=0.5):
        self.cmp_ids = cmp_ids
        self.omega = omega

    def __call__(self, seq):
        seq_len = len(seq)
        pool_len = max(1, int(seq_len * self.omega))
        pooled_seq = seq.copy()
        start = random.randint(0, seq_len - pool_len)
        for i in range(start, start + pool_len):
            pooled_seq[i] = self.cmp_ids
        return (pooled_seq, seq), 3  # 返回 aug_type = 3

class Random:
    def __init__(self, args, tao=0.2, gamma=0.7, beta=0.2, omega=0.5):
        self.data_augmentation_methods = [
            Crop(tao=tao),
            Mask(gamma=gamma),
            Reorder(beta=beta),
            Pooling(cmp_ids=args.compress_id, omega=omega)
        ]
        self.weights = [1] * len(self.data_augmentation_methods)
        print("Total augmentation numbers: ", len(self.data_augmentation_methods))

    def __call__(self, sequence):
        aug_type = []
        augment_method_idx_1 = random.randint(0, len(self.data_augmentation_methods) - 1)
        aug_type.append(augment_method_idx_1)
        augment_method_1 = self.data_augmentation_methods[augment_method_idx_1]

        weights = self.weights.copy()
        weights[augment_method_idx_1] += len(weights) - 2
        augment_method_idx_2 = random.choices(list(range(len(weights))), weights, k=1)[0]
        aug_type.append(augment_method_idx_2)
        augment_method_2 = self.data_augmentation_methods[augment_method_idx_2]

        result1, type1 = augment_method_1(sequence)
        result2, type2 = augment_method_2(sequence)
        return [result1, result2], [type1, type2]