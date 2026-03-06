"""
自适应半径ECFP（Extended Connectivity Fingerprint）模块

根据分子重原子数动态选择Morgan指纹半径：
  重原子数 N < 20  → radius = 1（小分子，局部特征足够）
  20 ≤ N < 40      → radius = 2（中等分子，标准覆盖）
  N ≥ 40           → radius = 3（大分子，需更广子结构）
"""

from rdkit import Chem
from rdkit.Chem import AllChem, rdMolDescriptors
import numpy as np


def get_adaptive_radius(mol, min_r=1, max_r=3):
    """根据重原子数确定自适应半径"""
    N = mol.GetNumHeavyAtoms()
    if N < 20:
        return min(max(1, min_r), max_r)
    elif N < 40:
        return min(max(2, min_r), max_r)
    else:
        return min(max(3, min_r), max_r)


def adaptive_ecfp(mol, min_r=1, max_r=3, nBits=2048):
    """
    自适应半径ECFP：按重原子数动态选择Morgan指纹半径

    :param mol: RDKit Mol对象
    :param min_r: 最小允许半径
    :param max_r: 最大允许半径
    :param nBits: 指纹位数
    :return: numpy array, 长度为nBits的二值指纹向量
    """
    r = get_adaptive_radius(mol, min_r, max_r)
    fp = AllChem.GetMorganFingerprintAsBitVect(mol, radius=r, nBits=nBits)
    return np.array(fp)


def adaptive_ecfp_count(mol, min_r=1, max_r=3):
    """
    自适应半径ECFP（计数型，非比特向量）：用于SAS评分等场景

    :param mol: RDKit Mol对象
    :param min_r: 最小允许半径
    :param max_r: 最大允许半径
    :return: Morgan fingerprint (count-based, unhashed)
    """
    r = get_adaptive_radius(mol, min_r, max_r)
    fp = rdMolDescriptors.GetMorganFingerprint(mol, r)
    return fp


def adaptive_tanimoto_similarity(mol1, mol2, min_r=1, max_r=3, nBits=2048):
    """
    基于自适应ECFP的Tanimoto相似度

    两个分子各自使用自适应半径生成指纹，再计算Tanimoto相似度。

    :param mol1: RDKit Mol对象
    :param mol2: RDKit Mol对象
    :param min_r: 最小允许半径
    :param max_r: 最大允许半径
    :param nBits: 指纹位数
    :return: float, Tanimoto相似度 [0, 1]
    """
    from rdkit.DataStructs import TanimotoSimilarity as _tanimoto

    r1 = get_adaptive_radius(mol1, min_r, max_r)
    r2 = get_adaptive_radius(mol2, min_r, max_r)
    # 相似度比较时使用两者中较大的半径，保证一致性
    r = max(r1, r2)
    fp1 = AllChem.GetMorganFingerprintAsBitVect(mol1, radius=r, nBits=nBits)
    fp2 = AllChem.GetMorganFingerprintAsBitVect(mol2, radius=r, nBits=nBits)
    return _tanimoto(fp1, fp2)


def batch_adaptive_ecfp(mols, min_r=1, max_r=3, nBits=2048):
    """
    批量计算自适应ECFP指纹

    :param mols: RDKit Mol对象列表
    :param min_r: 最小允许半径
    :param max_r: 最大允许半径
    :param nBits: 指纹位数
    :return: numpy array, shape (len(mols), nBits)
    """
    fps = []
    for mol in mols:
        if mol is not None:
            fps.append(adaptive_ecfp(mol, min_r, max_r, nBits))
        else:
            fps.append(np.zeros(nBits, dtype=int))
    return np.array(fps)


if __name__ == "__main__":
    # 示例
    test_smiles = [
        ("CC(=O)OC1=CC=CC=C1C(=O)O", "阿司匹林"),               # 小分子
        ("CC12CCC3C(C1CCC2O)CCC4=CC(=O)CCC34C", "睾酮"),         # 中等分子
        ("CC1=C2C=C(C=CC2=NC(=C1)C3=CC4=C(N3)C=C(C=C4)NC(=O)C5=CC=C(C=C5)CN6CCN(CC6)C)OC7=CC=CC(=C7)F", "大分子示例"),
    ]

    for smi, name in test_smiles:
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            print(f"{name}: 无法解析SMILES")
            continue
        N = mol.GetNumHeavyAtoms()
        r = get_adaptive_radius(mol)
        fp = adaptive_ecfp(mol)
        print(f"{name}: 重原子数={N}, 自适应半径r={r}, 指纹长度={len(fp)}, 活跃位数={fp.sum()}")