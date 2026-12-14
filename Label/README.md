# UNet 训练数据标注程序 (unet_annotator.py)

按 demo 示意图,在每张脑切片上标注 **46 个关键点**(● 圆点 + ★ 星点,都是需要标注的点),其中包括脑部外轮廓。程序把这些点组装成 UNet(us2mesh)需要的 **固定顶点数、固定顺序** 的 2D 网格并自动导出。界面沿用 `ixi_annotator.py`(Tkinter,JSON 自动保存,支持 `.nii/.nii.gz` 轴向切片,也支持 png/jpg/tif/bmp)。

## 点位布局(与 demo 一致,共 8 组 / 46 点:34 个● + 12 个★)

| 组 | 类型 | 点数 | 说明 |
|---|---|---|---|
| Brain outline | 闭合轮廓 | 14 (13● + 1★) | 从最上方点开始顺时针;★ 在轮廓右端中线处;相邻点之间自动插 3 个平滑顶点 |
| Left short line | 线 | 2● | demo 最左的短线 |
| Left upper arc / Left lower arc | 弧 | 各 3 (2● + 1★) | 左侧上下两条小弧,★ 在中间 |
| Center structure | 折线(2 条) | 11 (7● + 4★) | 绿色,由原来的红/粉/绿/浅蓝四组合并。**主链**(先标):上端★→●→●→★→●(中心)→★→●→●→下端★;**中线**(后标):左端●、右端●,线穿过中心点。原先红/粉钩上最靠右和中间的两个点(上下各 2 个)已删除 |
| Right bracket | 折线 | 7 (4● + 3★) | 右侧"]"形:●★●★●★●(第 2、4、6 个点是星点) |
| Right inner arc | 弧 | 3 (2● + 1★) | ●★● |
| Right strip line | 线 | 3 (2● + 1★) | 青色:●★●。★ 在轴上;上下两个●分别位于对应的蓝色点和紫色点之间的连线上,两条线段与蓝色“]”形右侧的两条线段平行 |

参考图现已**沿水平中线(y = 541)严格轴对称**:中线上的点(Left short line、绿色的中线和中心点、Right strip line 的★ 等)落在轴上,其余每个点在轴的另一侧都有 x 相同、y 镜像的对应点(上/下弧、绿色结构和蓝色“]”形折线的上下两半、青色线的上下两端、外轮廓上下两半)。参考图里用虚线画出了这条轴;`unet_schema.json` 中的 `symmetry_axis_y` 记录轴的位置。

(“Left/Right”指 demo 图中的画面左右,不是解剖学左右;组名可在 `unet_schema.json` 里随意改。)

右侧三颗横排的星:左边那颗是 Right bracket 的中点,右边那颗是 Brain outline 的★,中间那颗是 Right strip line 的★(青色线的上下两端各有一个●),所以它们各标一次,不会重复。

## 运行

```sh
pip install -r requirements_unet_annotator.txt
python unet_annotator.py "D:\BrainNet\Data"
# 可选: --schema unet_schema.json  --annotations xxx.json  --out D:\BrainNet\UNet_data
```

## 操作

- 右侧 **Reference map** 就是 demo 的缩略图:黄圈 = 当前该标的点;空心 = 未标,实心 = 已标。
- 左键点击图像:放置黄圈指示的那个点,然后自动跳到下一个未标的点。**标注顺序:按颜色(组)逐组标完,组与组之间先内后外、从左到右;组内的点沿线的顺序依次标(从线靠左的一端开始;闭合轮廓从最左点开始、保持顺时针)**。默认顺序:Left short line(灰)→ Left upper arc(橙)→ Left lower arc(黄)→ Center structure(绿)→ Right bracket(蓝)→ Right inner arc(黄绿)→ Right strip line(青)→ 最后是 Brain outline(紫,外轮廓)。绿色组先从上端★沿主链一路标到下端★(共 9 点),最后标中线的左端、右端;外轮廓从最左点开始顺时针一圈。右侧有一条彩色标签显示当前是第几组、哪种颜色;图像上每个点旁的数字是它的总序号(1–46)。
- 想先标别的点:点参考图上的点,或用下拉框选组,或 ↑/↓ 切换上/下一个点。
- **拖动已放置的点** 微调;点击已放置的点 = 选中它(再点图像可移动它);`Delete` 清除当前点。
- `Z` / Backspace 撤销(包括移动);`Reset group` 清空当前组;`Clear sample` 清空整张图。
- 滚轮切片(NIfTI);Ctrl+滚轮缩放,右键/中键拖动平移,`F` 适应窗口,`N`/`P` 下一张/上一张。
- 全部 46 点标完即自动导出该样本;之后改动会自动同步,撤销到不完整会自动删除导出文件。

## 输出

- `<文件夹>/unet_annotations.json`:点坐标原始记录(每次操作自动保存,可续标)。
- `<文件夹>/unet_data/`(或 `--out`):

```
unet_data/
  images/<id>.png      屏幕上看到的灰度图(NIfTI 为该切片)
  meshes/<id>.npy      (V,2) float32,像素坐标 (x=列, y=行),V = 88
  topology.json        edges(外轮廓为闭环,其余为折线链)+ vertex_labels + 额外信息
```

V = 88:外轮廓 56(14 点 × 4)+ 其余各组顶点 = 点数(共 32)(每点就是一个顶点,不额外插值)。
`topology.json` 里另含 `vertex_kinds`(每个顶点是 dot / star / interp)和 `groups`(各组顶点范围),训练代码会忽略这些字段,可用于以后给星点加权等。

直接训练:`python train.py --data D:\BrainNet\UNet_data --out runs/exp1`

## Delaunay 三角剖分

- 按 **template(参考图)** 的 46 个点做一次 Delaunay 三角剖分(共 76 个三角形,去掉了外轮廓之外和零面积的三角形),所有样本共用同一套连接关系,所以拓扑是固定的。
- 一张图的 46 个点全部标完后,图像上会自动叠加三角网(青色细线)。**翻转的三角形**(点的相对位置和 template 相反,通常说明某个点标错或标反)会用红色半透明填充,右侧状态栏显示 `Triangulation: 76 triangles, N flipped`,可用来快速自查标注。勾选框或 `T` 键可开关显示;参考图里也用暗线画出了这套三角网。
- 导出时额外写 `unet_data/triangulation.json`(`faces` 已换算成 88 顶点网格里的顶点编号,`landmark_vertex` 给出每个标注点对应的顶点编号)。
- 默认 **不** 写进 `topology.json`:UNet 的 `rasterize` 一旦看到 faces,就只用三角形生成分割标签(每个三角形按第一个顶点的类别填色),会把全脑拼成碎块,破坏现在的外轮廓/线条标签。如果你想启用 UNet 的 flip 损失和三角形邻接,可加参数 `--faces-in-topology`,同时需要自己接受/调整分割标签的生成方式。
- 需要 `scipy`(可选);没装时自动使用内置的 Delaunay 实现,结果相同。

## 自定义

`strokes`:一个组可以不是单条线,而是若干条折线(点编号列表,可共用点),例如绿色组 `"strokes": [[0, 7, 1], [2, 3, ..., 12]]`;此时必须 `closed=false`、`verts_per_segment=1`,组内标注顺序就是点的书写顺序。`migrate_from`:`[{"name": 旧组名, "index_map": [旧点0对应的新点编号, null(=丢弃), ...]}]`,用于升级旧标注文件。

顺序由 schema 的 `sequence` 决定:`"group-left-to-right"`(默认:逐组标完,组按其最左点从左到右排,带 `"outer": true` 的组最后;组内点沿线的顺序)、`"left-to-right"`(所有点统一从左到右扫一遍,外轮廓最后)或 `"group"`(按 schema 里的书写顺序)。顺序只影响“下一个提示哪个点”,不改变顶点编号和导出的网格。

外轮廓默认只画线、不填充;如需填充,在该组里加 `"fill": true`。

**升级旧标注文件:** 如果 schema 改过(例如合并/删除点、调整点的顺序),打开旧的 `unet_annotations.json` 时程序会弹出选择框,而不是直接报错退出:
- **Yes**:保留定义没变的组里已标的点(只改了点类型 ●↔★ 的组,点位和顺序不变,也会原样保留),并按 schema 里的 `migrate_from` 对应关系把旧组的点搬进新组(例如旧的中线、两个钩、"]"形的点,或上一版 13 点的绿色组,会按新的顺序自动搬进新的绿色 Center structure,被删除的点丢弃;旧的青色单星会变成新青色线的中间星点),只需补标新增/改动的点;变得不完整的样本会从导出数据里移除,补标完成后自动重新导出。
- **No**:从空白开始。
- **Cancel**:退出,什么都不改。
前两种情况下旧文件都会先备份成 `unet_annotations.backup-时间.json`,同目录下的 `unet_data` 里过期的网格和 `topology.json` 也会同步更新。

`unet_schema.json`(`--schema` 指定;`--dump-schema 文件` 可导出内置默认值)中每个组可设:
`closed`(闭合轮廓)、`verts_per_segment`(相邻点之间的顶点数,1 = 只用标注点;>1 = 样条插值)、`class`(同名 class 的组共享分割标签)、`points`(每点 `kind` = dot/star,`xy` = 参考图坐标)。

## 注意

- 每张图的 46 个点必须按**相同的解剖含义**标注,点的编号就是顶点编号,这是训练能否收敛的关键。参考图只给出相对布局,具体每个点对应脑的哪个位置请你自己统一定义;切片方向(前后/左右)也需要保持一致。
- 样本 ID:普通图片沿用文件名(UNet 按第一个 `_` 之前的部分划分受试者,至少 3 个受试者);NIfTI 为 `<文件名>_s<切片号>`。
- 改动 schema(点数/类型/顺序)后不能继续用旧的标注 JSON,程序会拒绝加载;旧版 v1 文件同样不兼容,请换新的 `--annotations`。
- 没有三角面,UNet 的 flip 损失不起作用,其余损失和分割辅助标签正常。
