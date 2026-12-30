"""Constant dictionary for every training image. Zero is unknown."""
from pathlib import Path
import json,colorsys,os
ROOT=Path(__file__).resolve().parents[1]
HOME=Path(os.getenv('SEM9_HOME','/dev/shm/gsn9/root'))
OUT=Path(os.getenv('SEM9_OUT',ROOT/'ray/labels'))
TEXT=['a tin can','a pair of slippers','a loudspeaker','a bowl','a license plate','a headlight','a handle','a tree trunk','a windshield']
ZH='''墙面 建筑 天空 地板 树木 天花板 道路 床 窗户 草地
橱柜 人行道 人 泥土 门 桌子 山 植物 窗帘 椅子
汽车 水面 画作 沙发 架子 房屋 海 镜子 地毯 田地
扶手椅 座位 围栏 书桌 岩石 衣柜 灯 浴缸 栏杆 靠垫
底座 盒子 柱子 标牌 抽屉柜 柜台 沙地 水槽 高楼 壁炉
冰箱 看台 小路 台阶 跑道 箱子 台球桌 枕头 纱门 楼梯
河流 桥 书柜 百叶窗 茶几 马桶 花 书 丘陵 长椅
台面 炉灶 棕榈树 厨房岛台 电脑 转椅 船 吧台 游戏机 棚屋
公交车 毛巾 光源 卡车 塔 吊灯 遮阳篷 路灯 亭子 电视
飞机 土路 衣物 杆 地面 扶手 扶梯 脚凳 瓶子 餐边柜
海报 舞台 厢型车 轮船 喷泉 传送带 顶棚 洗衣机 玩具 游泳池
凳子 桶 篮子 瀑布 帐篷 包 摩托车 摇篮 烤箱 球
食物 台阶面 储罐 商标 微波炉 花盆 动物 自行车 湖 洗碗机
屏幕 毛毯 雕塑 顶罩 壁灯 花瓶 信号灯 托盘 垃圾桶 风扇
码头 显像管 盘子 显示器 公告板 淋浴 暖气片 玻璃杯 钟表 旗帜
罐头 拖鞋 扬声器 碗 车牌 车灯 手柄 树干 挡风玻璃'''.split()
def palette(i):
 if not i:return '#748593'
 rgb=colorsys.hsv_to_rgb((.49+i*.61803398875)%1,.57+.22*(i%3)/2,.96-.16*(i%4)/3)
 return '#%02x%02x%02x'%tuple(round(x*255)for x in rgb)
def write():
 labels=json.loads((HOME/'ade/config.json').read_text())['id2label']
 en=['unobserved']+[labels[str(i)].strip()for i in range(150)]+TEXT
 assert len(ZH)+1==len(en)==160
 d={str(i):dict(zh=zh,en=en[i],color=palette(i))for i,zh in enumerate(['未确定']+ZH)}
 OUT.mkdir(parents=True,exist_ok=True)
 (OUT/'classes.json').write_text(json.dumps(d,ensure_ascii=False,separators=(',',':')))
 return d
if __name__=='__main__':print(write()['151'])
