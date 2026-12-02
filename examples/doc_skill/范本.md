# 范本短片 · 橘猫窗台 H3 分镜块

## 范本说明（导入时忽略本节，可留可删）

这份文件本身就是一份零错误、可直接导入的最小台本——把「节目简介 / 外壳 /
分镜块」里的示例内容换成你的即可导入；本说明节导入时被解析器完全忽略。
让 AI 写台本时，把本文件整体发给它当格式示例，并要求它逐条自检下面的硬规则；
导入若报错，把红色诊断原文贴回给 AI 修正后重新导入。

### 文档只需要四部分

- 一级标题：片名（第一行以 `# ` 开头）。
- 节目简介：一句话，20 字以内。
- 外壳：全片总提示词，七个英文字段名固定不变（subject_definitions /
  scene_and_lighting / summary / retention_analysis / overall_soundscape /
  non_diegetic_music / image_quality），顺序可换；缺字段会有黄色警告。
- 分镜块：每个「分镜块 N」标题一块，标题下面直接写这一镜的提示词正文。

### 分镜块硬规则（违反会挡导入）

- 时长：整数秒，1–15 秒；建议每块不超过 8 秒（超过只警告不拦截）。
- 块号 N：从 1 开始、连续编号。
- 块内镜头：以 `[Shot 1]` 开头，最多两个镜头（[Shot 1] / [Shot 2]），编号必须连续。
- 双镜切点：写在第二个镜头行内，如 `At 00:03.000`——必须整秒（.000 结尾）
  且小于本块时长。
- 提示词：直接写正文，建议英文画面描述；有对白可用 `<d>[Chinese] 台词</d>` 包住（可选）。
- 不需要切块总表、不需要绝对时间轴：导入只读取每块的提示词、时长与外壳，
  时间轴由管线自己累计。缺总表时导入会提示一条「未找到切块总表」的黄色
  警告——正常，可忽略。
- Word/WPS 用户：标题用「标题1」样式、分镜块标题加粗、另存为 .docx 同样能导入。

## 节目简介

一只橘猫的窗台午后

## 外壳

```
subject_definitions:
<主体> 一只三岁橘猫「团团」：短毛、微胖、左耳有一处小缺口。形象在所有分镜中完全一致，不因镜头切换、光线或距离改变。

scene_and_lighting:
白天朝南公寓的窗台：柔和自然光从画面左侧射入，米色窗帘与浅色木地板；光比平缓、阴影柔和不死黑，全片光线方向与色温保持一致。

summary:
[text-to-video] 全片约 16 秒，由 3 个整数秒分镜块组成，每块不超过 8 秒；镜头在窗台全景与脸部特写之间切换，每块最多一个切点；无字幕、无水印，画面中不出现任何文字。

retention_analysis:
橘猫「团团」（出现在所有分镜）：fully_preserved——毛色、体态、左耳缺口逐镜保持一致，不做任何重新诠释或替换。

overall_soundscape:
安静室内底噪：轻微窗外街声与空调低鸣；猫爪踩踏与呼噜声随动作出现；无爆音、无电流声、无数字静音。

non_diegetic_music:
无配乐。

image_quality:
实拍质感：焦点锁定猫眼与毛发细节，浅景深、低噪点；全片曝光与色温一致，无闪烁、无运动拖影；画面中无任何文字、标识或水印。
```

## 分镜块

**分镜块 1 · 5 s**
```
[Shot 1] A static window-side medium shot. The orange cat Tuantuan sits upright on the sunlit windowsill, tail curled around its paws, slowly blinking at the camera; dust motes drift through the light beam. Quiet room tone under a soft purr.
```

**分镜块 2 · 6 s**
```
[Shot 1] A close-up on the cat's face. It suddenly turns its head toward the window, ears perking, as a small bird lands on the outer sill.
[Shot 2] At 00:03.000, the shot cuts to a wider angle from behind the cat. It presses one front paw against the glass; the bird flutters away.
```

**分镜块 3 · 5 s**
```
[Shot 1] A front-on medium shot. The cat settles back down, curling into a loose ball as the sunlight warms its fur; the shot holds gently to the end.
```
