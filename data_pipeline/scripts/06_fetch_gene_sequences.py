#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
获取L1000 Landmark基因序列
==========================
从NCBI获取978个landmark基因的mRNA序列。

策略：
1. 优先使用L1000 geneinfo中的Entrez Gene ID直接获取
2. 如果失败，尝试使用Gene Symbol转换后获取
3. 支持断点续传、缓存、并发

使用方法:
    # 1. 先验证基因信息格式
    python scripts/06_fetch_gene_sequences.py --check
    
    # 2. 获取基因序列
    python scripts/06_fetch_gene_sequences.py --fetch
    
    # 3. 断点续传（跳过已缓存的）
    python scripts/06_fetch_gene_sequences.py --fetch --resume

输出:
    outputs/gene_data/
    ├── gene_info.csv              # 基因元信息（含序列状态）
    ├── gene_sequences.json        # 基因序列 {gene_id: sequence}
    ├── gene_sequences.fasta       # FASTA格式序列
    ├── symbol_to_entrez.json      # Symbol到Entrez ID映射
    ├── failed_genes.csv           # 获取失败的基因
    └── sequence_cache.json        # 缓存（支持断点续传）
"""

import argparse
import json
import logging
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pandas as pd
from tqdm import tqdm
import requests

# 添加项目根目录
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from config import *

# 尝试导入Biopython
try:
    from Bio import Entrez, SeqIO
    BIOPYTHON_AVAILABLE = True
except ImportError:
    BIOPYTHON_AVAILABLE = False
    print("提示: Biopython未安装，将使用requests替代")
    print("建议安装: pip install biopython")

# --- NCBI配置 ---
NCBI_CONFIG = {
    "email": os.environ.get("NCBI_EMAIL", "").strip(),
    "api_key": os.environ.get("NCBI_API_KEY", "").strip(),
    "max_workers": 5,              # 并发数
    "api_retries": 5,              # 重试次数
    "cache_batch_size": 20,        # 每N个保存一次缓存
    "max_seq_length": 50000,       # 最大序列长度
    "delay_between_requests": 0.12, # 请求间隔（秒）
}

# 设置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler("fetch_gene_sequences.log", mode='a'),
        logging.StreamHandler(sys.stdout)
    ]
)


def setup_entrez():
    """配置Entrez"""
    if not NCBI_CONFIG['email']:
        raise RuntimeError(
            "NCBI_EMAIL is required for NCBI E-utilities requests. "
            "Set it to a valid contact email before using --check or --fetch."
        )
    if BIOPYTHON_AVAILABLE:
        Entrez.email = NCBI_CONFIG['email']
        if NCBI_CONFIG['api_key']:
            Entrez.api_key = NCBI_CONFIG['api_key']


def ncbi_request_params(**params) -> Dict:
    """Attach the required contact email and optional API key."""
    params['email'] = NCBI_CONFIG['email']
    if NCBI_CONFIG['api_key']:
        params['api_key'] = NCBI_CONFIG['api_key']
    return params


def load_geneinfo() -> pd.DataFrame:
    """加载L1000基因信息"""
    logging.info(f"Loading geneinfo from {GENEINFO_FILE}...")
    df = pd.read_csv(GENEINFO_FILE, sep="\t")
    logging.info(f"  Loaded {len(df)} genes")
    return df


def get_landmark_genes(geneinfo: pd.DataFrame) -> pd.DataFrame:
    """获取landmark基因"""
    if 'feature_space' in geneinfo.columns:
        landmark = geneinfo[geneinfo['feature_space'] == 'landmark'].copy()
    else:
        landmark = geneinfo.head(978).copy()
    
    logging.info(f"  Landmark genes: {len(landmark)}")
    return landmark


def check_gene_info():
    """检查基因信息格式，验证如何获取序列"""
    print("=" * 70)
    print("检查L1000基因信息")
    print("=" * 70)
    
    geneinfo = load_geneinfo()
    landmark = get_landmark_genes(geneinfo)
    
    print(f"\n[基因信息表结构]")
    print(f"  总基因数: {len(geneinfo)}")
    print(f"  Landmark基因数: {len(landmark)}")
    print(f"  列名: {list(geneinfo.columns)}")
    
    print(f"\n[前10个Landmark基因]")
    display_cols = ['gene_id', 'gene_symbol', 'gene_title', 'feature_space']
    available_cols = [c for c in display_cols if c in landmark.columns]
    print(landmark[available_cols].head(10).to_string())
    
    print(f"\n[基因ID类型分析]")
    
    # 检查gene_id
    if 'gene_id' in landmark.columns:
        sample_ids = landmark['gene_id'].head(10).tolist()
        print(f"  gene_id 样例: {sample_ids}")
        print(f"  gene_id 类型: {landmark['gene_id'].dtype}")
        
        # 检查是否是Entrez ID（纯数字）
        try:
            numeric_ids = pd.to_numeric(landmark['gene_id'], errors='coerce')
            n_numeric = numeric_ids.notna().sum()
            print(f"  数值型ID数量: {n_numeric}/{len(landmark)}")
            
            if n_numeric == len(landmark):
                print(f"  ✓ gene_id 是 Entrez Gene ID（可直接用于NCBI查询）")
                id_type = "entrez"
            else:
                print(f"  ✗ gene_id 不全是数值，需要通过Symbol转换")
                id_type = "mixed"
        except:
            id_type = "unknown"
    else:
        id_type = "none"
        print(f"  ✗ 没有gene_id列")
    
    # 检查gene_symbol
    if 'gene_symbol' in landmark.columns:
        sample_symbols = landmark['gene_symbol'].head(10).tolist()
        print(f"\n  gene_symbol 样例: {sample_symbols}")
        n_symbols = landmark['gene_symbol'].notna().sum()
        print(f"  有效symbol数量: {n_symbols}/{len(landmark)}")
    
    # 验证一个基因
    print(f"\n[验证NCBI查询]")
    test_gene = landmark.iloc[0]
    gene_id = str(test_gene['gene_id'])
    gene_symbol = test_gene.get('gene_symbol', '')
    print(f"  测试基因: {gene_symbol} (ID: {gene_id})")
    
    setup_entrez()
    
    # 测试通过Entrez ID获取
    print(f"  尝试通过Entrez ID获取...")
    try:
        seq = fetch_sequence_by_entrez_id(gene_id, retries=2)
        if seq:
            print(f"  ✓ 成功！序列长度: {len(seq)}")
            print(f"  序列前100bp: {seq[:100]}...")
        else:
            print(f"  ✗ 通过Entrez ID获取失败")
            
            # 尝试通过Symbol
            print(f"  尝试通过Symbol转换...")
            entrez_id = convert_symbol_to_entrez(gene_symbol)
            if entrez_id:
                print(f"  ✓ Symbol转换成功: {gene_symbol} -> {entrez_id}")
                seq = fetch_sequence_by_entrez_id(entrez_id, retries=2)
                if seq:
                    print(f"  ✓ 序列获取成功！长度: {len(seq)}")
    except Exception as e:
        print(f"  ✗ 错误: {e}")
    
    print(f"\n[建议]")
    print(f"  1. 运行 --fetch 开始批量获取序列")
    print(f"  2. 如果中断，使用 --fetch --resume 断点续传")
    print(f"  3. 预计耗时: 978个基因约需30-60分钟")
    
    return landmark


def convert_symbol_to_entrez(symbol: str, retries: int = 3) -> Optional[str]:
    """将Gene Symbol转换为Entrez Gene ID"""
    for attempt in range(retries):
        try:
            time.sleep(NCBI_CONFIG['delay_between_requests'])
            
            if BIOPYTHON_AVAILABLE:
                handle = Entrez.esearch(
                    db="gene",
                    term=f'"{symbol}"[Gene Name] AND "Homo sapiens"[Organism]',
                    retmax=1
                )
                record = Entrez.read(handle)
                handle.close()
                if record['IdList']:
                    return record['IdList'][0]
            else:
                url = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi"
                params = ncbi_request_params(**{
                    'db': 'gene', 
                    'retmax': 1, 
                    'retmode': 'json',
                    'term': f'"{symbol}"[Gene Name] AND "Homo sapiens"[Organism]'
                })
                resp = requests.get(url, params=params, timeout=30)
                if resp.status_code == 200:
                    id_list = resp.json().get('esearchresult', {}).get('idlist', [])
                    if id_list:
                        return id_list[0]
            return None
        except Exception as e:
            logging.debug(f"Symbol转换失败 {symbol}: {e}")
            time.sleep(2 ** attempt)
    return None


def fetch_sequence_by_entrez_id(entrez_id: str, retries: int = 5) -> Optional[str]:
    """根据Entrez Gene ID获取mRNA序列"""
    
    # 搜索策略：从严格到宽松
    search_terms = [
        f'("{entrez_id}"[Gene ID]) AND "Homo sapiens"[Organism] AND "biomol mrna"[Properties] AND refseq[filter]',
        f'("{entrez_id}"[Gene ID]) AND "Homo sapiens"[Organism] AND refseq[filter]',
        f'("{entrez_id}"[Gene ID]) AND "Homo sapiens"[Organism] AND "biomol rna"[Properties]',
        f'"{entrez_id}"[Gene ID] AND "Homo sapiens"[Organism]',
    ]
    
    for attempt in range(retries):
        try:
            for term in search_terms:
                time.sleep(NCBI_CONFIG['delay_between_requests'])
                
                if BIOPYTHON_AVAILABLE:
                    handle = Entrez.esearch(db="nuccore", term=term, retmax=1)
                    record = Entrez.read(handle)
                    handle.close()
                    ids = record.get('IdList', [])
                    
                    if ids:
                        time.sleep(NCBI_CONFIG['delay_between_requests'])
                        handle = Entrez.efetch(db="nuccore", id=ids[0], 
                                              rettype="fasta", retmode="text")
                        seq_record = SeqIO.read(handle, "fasta")
                        handle.close()
                        seq = str(seq_record.seq)
                        if len(seq) > NCBI_CONFIG['max_seq_length']:
                            seq = seq[:NCBI_CONFIG['max_seq_length']]
                        return seq
                else:
                    search_url = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi"
                    params = ncbi_request_params(**{
                        'db': 'nuccore', 
                        'term': term, 
                        'retmax': 1, 
                        'retmode': 'json'
                    })
                    resp = requests.get(search_url, params=params, timeout=30)
                    
                    if resp.status_code == 200:
                        ids = resp.json().get('esearchresult', {}).get('idlist', [])
                        if ids:
                            time.sleep(NCBI_CONFIG['delay_between_requests'])
                            fetch_url = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi"
                            fetch_params = ncbi_request_params(**{
                                'db': 'nuccore', 
                                'id': ids[0], 
                                'rettype': 'fasta',
                                'retmode': 'text'
                            })
                            fetch_resp = requests.get(fetch_url, params=fetch_params, timeout=60)
                            if fetch_resp.status_code == 200:
                                lines = fetch_resp.text.strip().split('\n')
                                seq = ''.join(lines[1:])
                                if len(seq) > NCBI_CONFIG['max_seq_length']:
                                    seq = seq[:NCBI_CONFIG['max_seq_length']]
                                return seq
            
            return None
            
        except Exception as e:
            logging.debug(f"Attempt {attempt+1} failed for {entrez_id}: {e}")
            time.sleep(2 ** attempt)
    
    return None


def fetch_single_gene(gene_row: dict) -> Tuple[str, str, Optional[str], Optional[str], Optional[str]]:
    """
    获取单个基因的序列
    
    策略：
    1. 先尝试用gene_id（Entrez ID）直接获取
    2. 如果失败，尝试用gene_symbol转换后获取
    
    Returns:
        (gene_id, gene_symbol, sequence, used_entrez_id, error_message)
    """
    gene_id = str(gene_row['gene_id'])
    gene_symbol = gene_row.get('gene_symbol', '')
    
    try:
        # 策略1: 直接用gene_id获取
        sequence = fetch_sequence_by_entrez_id(gene_id)
        if sequence:
            return (gene_id, gene_symbol, sequence, gene_id, None)
        
        # 策略2: 用symbol转换后获取
        if gene_symbol:
            converted_entrez_id = convert_symbol_to_entrez(gene_symbol)
            if converted_entrez_id and converted_entrez_id != gene_id:
                sequence = fetch_sequence_by_entrez_id(converted_entrez_id)
                if sequence:
                    return (gene_id, gene_symbol, sequence, converted_entrez_id, None)
        
        return (gene_id, gene_symbol, None, None, "所有策略均失败")
        
    except Exception as e:
        return (gene_id, gene_symbol, None, None, str(e))


def save_cache(cache_data: Dict, cache_path: Path):
    """保存缓存"""
    with open(cache_path, 'w') as f:
        json.dump(cache_data, f, indent=2)


def load_cache(cache_path: Path) -> Dict:
    """加载缓存"""
    if cache_path.exists():
        try:
            with open(cache_path, 'r') as f:
                return json.load(f)
        except:
            return {}
    return {}


def save_fasta(sequences: Dict[str, str], gene_info: pd.DataFrame, output_path: Path):
    """保存为FASTA格式"""
    id_to_symbol = dict(zip(
        gene_info['gene_id'].astype(str), 
        gene_info['gene_symbol']
    ))
    
    with open(output_path, 'w') as f:
        for gene_id, seq in sequences.items():
            symbol = id_to_symbol.get(gene_id, 'Unknown')
            f.write(f">{gene_id}|{symbol}\n")
            for i in range(0, len(seq), 80):
                f.write(seq[i:i+80] + '\n')


def fetch_gene_sequences(resume: bool = False):
    """获取所有landmark基因的序列"""
    print("=" * 70)
    print("获取L1000 Landmark基因序列")
    print("=" * 70)
    
    setup_entrez()
    
    # 创建输出目录
    output_dir = OUTPUT_DIR / 'gene_data'
    output_dir.mkdir(parents=True, exist_ok=True)
    
    cache_path = output_dir / 'sequence_cache.json'
    entrez_mapping_path = output_dir / 'symbol_to_entrez.json'
    
    # 加载基因信息
    geneinfo = load_geneinfo()
    landmark = get_landmark_genes(geneinfo)
    
    # 加载缓存
    if resume:
        sequence_cache = load_cache(cache_path)
        entrez_mapping = load_cache(entrez_mapping_path)
        logging.info(f"已加载 {len(sequence_cache)} 条缓存序列")
    else:
        sequence_cache = {}
        entrez_mapping = {}
    
    # 确定需要获取的基因
    genes_to_fetch = []
    for _, row in landmark.iterrows():
        gene_id = str(row['gene_id'])
        if gene_id not in sequence_cache:
            genes_to_fetch.append(row.to_dict())
    
    logging.info(f"总基因: {len(landmark)}")
    logging.info(f"已缓存: {len(sequence_cache)}")
    logging.info(f"需获取: {len(genes_to_fetch)}")
    
    failed_genes = []
    
    if not genes_to_fetch:
        logging.info("所有序列已缓存，无需获取")
    else:
        batch_counter = 0
        
        with ThreadPoolExecutor(max_workers=NCBI_CONFIG['max_workers']) as executor:
            futures = {
                executor.submit(fetch_single_gene, gene): gene 
                for gene in genes_to_fetch
            }
            
            pbar = tqdm(as_completed(futures), total=len(futures), desc="获取基因序列")
            for future in pbar:
                gene_id, gene_symbol, sequence, used_entrez_id, error = future.result()
                
                if used_entrez_id:
                    entrez_mapping[gene_symbol] = used_entrez_id
                
                if sequence:
                    sequence_cache[gene_id] = sequence
                    batch_counter += 1
                    pbar.set_postfix({
                        '成功': len(sequence_cache), 
                        '失败': len(failed_genes)
                    })
                    
                    # 定期保存缓存
                    if batch_counter % NCBI_CONFIG['cache_batch_size'] == 0:
                        save_cache(sequence_cache, cache_path)
                        save_cache(entrez_mapping, entrez_mapping_path)
                else:
                    failed_genes.append({
                        'gene_id': gene_id,
                        'gene_symbol': gene_symbol,
                        'error': error
                    })
        
        # 最终保存缓存
        save_cache(sequence_cache, cache_path)
        save_cache(entrez_mapping, entrez_mapping_path)
    
    # 保存结果
    logging.info("\n保存结果...")
    
    # 1. JSON格式
    with open(output_dir / 'gene_sequences.json', 'w') as f:
        json.dump(sequence_cache, f)
    
    # 2. FASTA格式
    save_fasta(sequence_cache, landmark, output_dir / 'gene_sequences.fasta')
    
    # 3. 基因信息表（带序列状态）
    gene_info_df = landmark.copy()
    gene_info_df['gene_id_str'] = gene_info_df['gene_id'].astype(str)
    gene_info_df['has_sequence'] = gene_info_df['gene_id_str'].isin(sequence_cache)
    gene_info_df['sequence_length'] = gene_info_df['gene_id_str'].apply(
        lambda x: len(sequence_cache.get(x, ''))
    )
    gene_info_df.drop('gene_id_str', axis=1, inplace=True)
    gene_info_df.to_csv(output_dir / 'gene_info.csv', index=False)
    
    # 4. 失败列表
    if failed_genes:
        failed_df = pd.DataFrame(failed_genes)
        failed_df.to_csv(output_dir / 'failed_genes.csv', index=False)
        logging.warning(f"有 {len(failed_genes)} 个基因获取失败，见 failed_genes.csv")
    
    # 统计
    print("\n" + "=" * 70)
    print("获取完成！")
    print("=" * 70)
    print(f"  总基因数: {len(landmark)}")
    print(f"  成功获取: {len(sequence_cache)} ({len(sequence_cache)/len(landmark)*100:.1f}%)")
    print(f"  获取失败: {len(landmark) - len(sequence_cache)}")
    
    if sequence_cache:
        seq_lengths = [len(s) for s in sequence_cache.values()]
        print(f"  平均序列长度: {sum(seq_lengths)/len(seq_lengths):.0f} bp")
        print(f"  最短序列: {min(seq_lengths)} bp")
        print(f"  最长序列: {max(seq_lengths)} bp")
    
    print(f"\n输出文件:")
    print(f"  - {output_dir / 'gene_sequences.json'}")
    print(f"  - {output_dir / 'gene_sequences.fasta'}")
    print(f"  - {output_dir / 'gene_info.csv'}")
    print(f"  - {output_dir / 'symbol_to_entrez.json'}")
    if failed_genes:
        print(f"  - {output_dir / 'failed_genes.csv'}")


def main():
    parser = argparse.ArgumentParser(description='获取L1000基因序列')
    parser.add_argument('--check', action='store_true',
                        help='检查基因信息格式，验证NCBI查询')
    parser.add_argument('--fetch', action='store_true',
                        help='获取基因序列')
    parser.add_argument('--resume', action='store_true',
                        help='断点续传（跳过已缓存的）')
    args = parser.parse_args()
    
    if args.check:
        check_gene_info()
    elif args.fetch:
        fetch_gene_sequences(resume=args.resume)
    else:
        print("L1000 基因序列获取工具")
        print("=" * 50)
        print("\n请指定操作:")
        print("  --check   检查基因信息格式，验证NCBI查询")
        print("  --fetch   获取基因序列")
        print("  --resume  断点续传（与--fetch一起使用）")
        print("\n推荐流程:")
        print("  1. python scripts/06_fetch_gene_sequences.py --check")
        print("  2. python scripts/06_fetch_gene_sequences.py --fetch")
        print("  3. 如果中断: python scripts/06_fetch_gene_sequences.py --fetch --resume")


if __name__ == "__main__":
    main()
