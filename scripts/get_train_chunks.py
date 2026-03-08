#!/home/ma-user/anaconda3/envs/tinyllama_env/bin/python
"""
极简版：API获取文件列表，wget下载内容
带结构化日志系统
"""
import os
import json
import subprocess
import time
import sys
from datetime import datetime

# 配置
MIRROR = "https://hf-mirror.com"
REPO = "cerebras/SlimPajama-627B"
BASE_DIR = "/home/ma-user/sfs_turbo/sudetong/Datasets/slimpajama"

# 日志配置
LOG_BASE_DIR = "/home/ma-user/sfs_turbo/sudetong/Results/logs"
LOG_DETAILED = os.path.join(LOG_BASE_DIR, "download_detailed.log")
LOG_PROGRESS = LOG_DETAILED  # 进度日志和详细日志放在一起

def setup_logging():
    """设置日志目录和文件"""
    os.makedirs(LOG_BASE_DIR, exist_ok=True)
    
    # 清空详细日志文件（从头开始记录）
    with open(LOG_DETAILED, 'w') as f:
        f.write(f"=== SlimPajama-627B 下载日志开始 ===\n")
        f.write(f"开始时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"下载目录: {BASE_DIR}\n")
        f.write(f"镜像站点: {MIRROR}\n")
        f.write("=" * 60 + "\n\n")

def log_progress(message):
    """记录进度信息（同时输出到控制台和日志）"""
    timestamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    formatted_message = f"[{timestamp}] {message}"
    
    print(formatted_message)
    
    with open(LOG_PROGRESS, 'a') as f:
        f.write(formatted_message + "\n")

def get_file_list(api_url):
    """从API获取文件列表（自动处理分页）"""
    all_files = []
    cursor = None
    
    while True:
        try:
            # 构建URL
            url = f"{MIRROR}{api_url}?limit=1000"
            if cursor:
                url += f"&cursor={cursor}"
            
            # 调用curl获取JSON
            cmd = ["curl", "-s", url]
            result = subprocess.run(cmd, capture_output=True, text=True)
            data = json.loads(result.stdout)
            
            # 收集文件
            for item in data:
                if isinstance(item, dict) and item.get("type") == "file":
                    all_files.append({
                        "path": item["path"],
                        "size": item["size"]
                    })
            
            # 检查是否有下一页
            if isinstance(data, dict) and "cursor" in data:
                cursor = data["cursor"]
            else:
                cursor = None
            
            if not cursor:
                break
                
            time.sleep(0.5)  # 避免请求过快
                
        except Exception as e:
            print(f"获取文件列表失败: {e}")
            break
    
    return all_files

def download_with_wget(file_path, file_size, chunk_name, error_log_path):
    """用wget下载单个文件，检查完整性，输出重定向到日志"""
    # 构建下载URL和本地路径
    download_url = f"{MIRROR}/datasets/{REPO}/resolve/main/{file_path}"
    local_path = os.path.join(BASE_DIR, file_path)
    
    # 创建目录
    os.makedirs(os.path.dirname(local_path), exist_ok=True)
    
    # 检查文件是否已存在且完整
    if os.path.exists(local_path):
        if os.path.getsize(local_path) == file_size:
            return True  # 已完整下载
        else:
            # 记录不完整文件
            with open(LOG_DETAILED, 'a') as log:
                log.write(f"文件大小不匹配，重新下载: {file_path}\n")
            os.remove(local_path)  # 删除不完整的文件
    
    # 用wget下载，输出重定向到详细日志
    cmd = ["wget", "-c", "-O", local_path, download_url]
    
    try:
        # 记录开始下载
        with open(LOG_DETAILED, 'a') as log:
            log.write(f"\n{'='*80}\n")
            log.write(f"开始下载: {file_path} ({file_size/1024/1024:.1f}MB)\n")
            log.write(f"时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            log.write(f"{'='*80}\n")
        
        # 执行wget，输出重定向到日志文件
        with open(LOG_DETAILED, 'a') as log:
            result = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT)
        
        # 验证文件大小
        if os.path.exists(local_path) and os.path.getsize(local_path) == file_size:
            # 记录下载成功
            with open(LOG_DETAILED, 'a') as log:
                log.write(f"✓ 下载成功: {file_path}\n")
            return True
        else:
            # 记录大小验证失败
            with open(LOG_DETAILED, 'a') as log:
                actual_size = os.path.getsize(local_path) if os.path.exists(local_path) else 0
                log.write(f"✗ 大小验证失败: {file_path} (期望: {file_size}, 实际: {actual_size})\n")
            
            # 记录到错误日志
            with open(error_log_path, 'a') as err_log:
                err_log.write(f"大小验证失败: {file_path} (期望: {file_size}, 实际: {actual_size})\n")
            
            if os.path.exists(local_path):
                os.remove(local_path)
            return False
            
    except subprocess.CalledProcessError as e:
        # 记录下载失败
        with open(LOG_DETAILED, 'a') as log:
            log.write(f"✗ 下载失败: {file_path} - {e}\n")
        
        # 记录到错误日志
        with open(error_log_path, 'a') as err_log:
            err_log.write(f"下载失败: {file_path} - {e}\n")
        
        return False
    except Exception as e:
        # 记录其他异常
        with open(LOG_DETAILED, 'a') as log:
            log.write(f"✗ 下载异常: {file_path} - {e}\n")
        
        # 记录到错误日志
        with open(error_log_path, 'a') as err_log:
            err_log.write(f"下载异常: {file_path} - {e}\n")
        
        return False

def main():
    # 设置日志系统
    setup_logging()
    log_progress("开始 SlimPajama-627B 数据集下载")
    log_progress(f"详细日志: {LOG_DETAILED}")
    
    print("开始获取train目录结构...")
    
    # 1. 获取所有chunk目录
    log_progress("获取chunk列表...")
    cmd = ["curl", "-s", f"{MIRROR}/api/datasets/{REPO}/tree/main/train?recursive=false"]
    result = subprocess.run(cmd, capture_output=True, text=True)
    chunks_data = json.loads(result.stdout)
    
    chunks = []
    for item in chunks_data:
        if isinstance(item, dict) and item.get("type") == "directory":
            chunk_name = item["path"].split("/")[-1]
            if chunk_name.startswith("chunk"):
                chunks.append(chunk_name)
    
    chunks.sort(key=lambda x: int(x[5:]))
    log_progress(f"找到 {len(chunks)} 个chunk: {chunks}")
    
    # 2. 逐个chunk下载
    for chunk in chunks:
        chunk_start_time = time.time()
        log_progress(f"\n{'#'*80}")
        log_progress(f"开始处理 {chunk}")
        log_progress(f"开始时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        log_progress(f"{'#'*80}")
        
        # 创建chunk的错误日志文件
        error_log_path = os.path.join(LOG_BASE_DIR, f"{chunk}_errors.log")
        with open(error_log_path, 'w') as f:
            f.write(f"=== {chunk} 错误日志 ===\n")
            f.write(f"开始时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
        
        # 获取chunk下的文件列表
        api_url = f"/api/datasets/{REPO}/tree/main/train/{chunk}"
        files = get_file_list(api_url)
        
        log_progress(f"{chunk} 有 {len(files)} 个文件")
        
        # 下载每个文件
        success_count = 0
        failed_files = []
        
        for i, file_info in enumerate(files, 1):
            if download_with_wget(file_info["path"], file_info["size"], chunk, error_log_path):
                success_count += 1
            else:
                failed_files.append(file_info["path"])
            
            # 每下载100个文件显示一次进度（作为分隔符）
            if i % 100 == 0:
                progress_pct = (i / len(files)) * 100
                log_progress(f"[{chunk}] 进度: 已处理 {i}/{len(files)} 个文件 ({progress_pct:.1f}%)，成功: {success_count}")
        
        # chunk下载完成
        chunk_time = time.time() - chunk_start_time
        log_progress(f"{'#'*80}")
        log_progress(f"{chunk} 处理完成")
        log_progress(f"结束时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        log_progress(f"总用时: {chunk_time:.1f}秒 ({chunk_time/60:.1f}分钟)")
        log_progress(f"结果: {success_count}/{len(files)} 个文件成功")
        
        if failed_files:
            log_progress(f"失败文件数: {len(failed_files)}")
            # 记录前10个失败文件到进度日志
            for failed_file in failed_files[:10]:
                log_progress(f"  失败: {failed_file}")
            if len(failed_files) > 10:
                log_progress(f"  还有 {len(failed_files)-10} 个失败文件，详见错误日志")
        
        log_progress(f"{'#'*80}\n")
        
        # 等待一下，避免请求过快
        time.sleep(2)
    
    # 最终总结
    log_progress(f"{'='*80}")
    log_progress("所有chunk下载完成！")
    log_progress(f"结束时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    log_progress(f"日志文件: {LOG_DETAILED}")
    log_progress(f"{'='*80}")

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        log_progress("\n用户中断下载")
        sys.exit(0)
    except Exception as e:
        log_progress(f"\n程序错误: {e}")
        import traceback
        with open(LOG_DETAILED, 'a') as log:
            log.write(f"程序异常: {e}\n")
            traceback.print_exc(file=log)
        sys.exit(1)