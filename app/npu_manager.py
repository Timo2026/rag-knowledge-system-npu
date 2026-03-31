#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
NPU设备管理器 - 华为昇腾NPU资源管理
"""

import os
import logging
from typing import Optional, Dict, List
from dataclasses import dataclass

# 配置日志
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class NPUDevice:
    """NPU设备信息"""
    device_id: int
    name: str
    total_memory: int
    available_memory: int
    utilization: float


class NPUManager:
    """NPU设备管理器"""
    
    def __init__(self):
        self.initialized = False
        self.devices: List[NPUDevice] = []
    
    def initialize(self) -> bool:
        """初始化NPU环境"""
        try:
            import mindspore as ms
            from mindspore import context
            
            # 设置设备
            context.set_context(device_target="Ascend")
            
            self.initialized = True
            logger.info("NPU初始化成功")
            return True
            
        except ImportError:
            logger.error("请安装MindSpore: pip install mindspore")
            return False
        except Exception as e:
            logger.error(f"NPU初始化失败: {e}")
            return False
    
    def list_devices(self) -> List[NPUDevice]:
        """列出所有NPU设备"""
        if not self.initialized:
            logger.warning("NPU未初始化")
            return []
        
        devices = []
        
        try:
            # 使用npu-smi命令获取设备信息
            import subprocess
            result = subprocess.run(
                ["npu-smi", "info"],
                capture_output=True,
                text=True,
                timeout=10
            )
            
            if result.returncode == 0:
                # 解析npu-smi输出
                lines = result.stdout.split('\n')
                device_id = 0
                
                for line in lines:
                    if "NPU" in line or "Chip" in line:
                        # 简化解析
                        devices.append(NPUDevice(
                            device_id=device_id,
                            name=f"Ascend NPU {device_id}",
                            total_memory=32 * 1024 * 1024 * 1024,  # 假设32GB
                            available_memory=28 * 1024 * 1024 * 1024,
                            utilization=0.0
                        ))
                        device_id += 1
            
            self.devices = devices
            
        except FileNotFoundError:
            logger.warning("npu-smi命令不可用，使用默认配置")
            # 添加默认设备
            devices.append(NPUDevice(
                device_id=0,
                name="Ascend NPU 0",
                total_memory=32 * 1024 * 1024 * 1024,
                available_memory=28 * 1024 * 1024 * 1024,
                utilization=0.0
            ))
            self.devices = devices
        
        return devices
    
    def get_device_status(self, device_id: int = 0) -> Optional[Dict]:
        """获取指定设备状态"""
        if not self.devices:
            self.list_devices()
        
        for device in self.devices:
            if device.device_id == device_id:
                return {
                    "device_id": device.device_id,
                    "name": device.name,
                    "total_memory_gb": device.total_memory / (1024**3),
                    "available_memory_gb": device.available_memory / (1024**3),
                    "utilization": device.utilization
                }
        
        return None
    
    def is_available(self) -> bool:
        """检查NPU是否可用"""
        return self.initialized and len(self.devices) > 0
    
    def get_memory_info(self, device_id: int = 0) -> Dict:
        """获取内存信息"""
        status = self.get_device_status(device_id)
        
        if status:
            return {
                "total": status["total_memory_gb"],
                "available": status["available_memory_gb"],
                "used": status["total_memory_gb"] - status["available_memory_gb"]
            }
        
        return {"total": 0, "available": 0, "used": 0}


# 全局实例
npu_manager = NPUManager()


if __name__ == "__main__":
    # 测试
    print("=== NPU设备管理器测试 ===")
    
    if npu_manager.initialize():
        print("✅ NPU初始化成功")
        
        devices = npu_manager.list_devices()
        print(f"\n发现 {len(devices)} 个NPU设备:")
        
        for device in devices:
            print(f"  [{device.device_id}] {device.name}")
            print(f"      内存: {device.total_memory / (1024**3):.1f}GB")
        
        status = npu_manager.get_device_status(0)
        if status:
            print(f"\n设备状态: {status}")
    else:
        print("❌ NPU不可用")