# 同步数实验源码

[四版原理和结果](../../docs/w14-budget.md) · [参数定义](code/receiver.py) · [训练入口](code/fit.py) · [解码内核](code/receiver.js) · [一致性测试](../../tests/budget.test.cjs)

每版使用同一份 32 维三维特征和训练任务。所有工作台权重只导出原 W14 实际接受步数。建图可选 w14 和 clean。统一工作台使用 V0.0 和 w14 启动。实例 MLP 和点击后的语义类别头分别计算。

完整实验环境提供原始 FHGS 目录、冻结特征、相机、点选、历史训练输入和只读工作台数据包。仓库只提交源码和小型结果表，网页资产与场景需单独提供。复现训练时在独立工作目录中还原 input、refs 和对应的 spikive-w14-budget/physical。设定 SPIKIVE_DATA 指向数据根。需要恢复原始样本时从 code/budget.py 和 code/features.py 开始。code/fit.py 生成四组权重，code/export.py 和 code/studio.py 写入隔离的发布目录。内容变更后须同步网页脚本引用的摘要，并通过 code/validate.py、release.py seal、离线 replay.sh、score.sh 和 release.py preview。光学投影需要对应历史实验的评测模块与 SAM2 参考包。

相同场景复用高斯、点号和终端。签名校验拒绝错误模型、建图方式或其他步数。离线单击固定成员后换角，终端成员不再发送脉冲。
