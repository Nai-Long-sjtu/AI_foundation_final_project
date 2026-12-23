# Data & Approach · English speaker script

对应 [Merged.html](./Merged.html) 第 7–18 页。试讲目标共 6 分 30 秒。

| 部分 | 页码 | 目标时长 |
|---|---|---|
| Data | 7–8 | 1 分 20 秒（第 7 页 45 秒，第 8 页 35 秒） |
| Approach | 9–18 | 5 分 10 秒 |

只朗读英文正文。每个带页码的标题表示翻到新的一页。引用块是讲述提示，遇到「推进」时在当前页按一次右方向键，共 9 次。

## Data

### 07 · From single cells to 56,200 pseudo-bulk mixtures

> 接 Background。先面向听众提问。

How can we check our predictions? With real bulk data, we rarely know the true cell proportions or expression profiles.

So we build mixtures where we know both.

> 指左侧的 Tabula Sapiens 2.0 和筛选流程。

We filter single-cell data from Tabula Sapiens and merge similar subtypes.

> 指右侧示例，沿三行细胞数和比例讲到加权求和。

Let’s build one mixture. We draw proportions from a Dirichlet distribution and sample five thousand cells accordingly.

Type one makes up half the cells, so we give its mean profile half the weight.

We add up all three weighted profiles to get our pseudo-bulk signal.

> 指底部统计。

We build 562 batches and add Gaussian noise to half of them.

### 08 · Reference coverage and donor pairing

> 指左侧 Donor A 的三种细胞，再看表格前两行。

Which references do we give the model? We can provide all three profiles or randomly leave one out.

> 指第二行缺失的 Type 3，再指回左侧的混合样本，稍停。

Type three is still in the mixture. Only its reference is missing. That’s our semi-reference setting.

> 沿 Reference donor 一列，从 Donor A 指到 Donor B。

The mixture comes from donor A. The references can come from A or from another donor, B.

That gives us four scenarios.

> 指下方的 No Data Leakage。

To prevent data leakage, we keep each donor in just one split.

## Approach

### 09 · Method overview

> 接 Data。先指左上方的公式，再指架构图左侧的分叉。

We’ve just built mixtures. Now let’s work backwards. Given X, can we recover both the proportions P and the expression profiles E?

Both methods start with NMF and reference matching. From there, we explore two approaches: an alternating solver and an attention model.

### 10 · Weighted NMF

> 等高亮出现，指向 Bulk mixtures 和 Weighted NMF。

What can we learn from the mixtures alone?

### 11 · NMF initialization

> 第一部分。沿 X、W、H 从左向右讲。

Here we have a hundred mixtures and eight hundred genes. We use weighted NMF, or non-negative matrix factorization. We set K to six, so H contains six shared profiles. W gives their weights in each mixture.

> **推进 1** · 等红色的列和行变化。

Are those weights proportions? Watch the red component. Double its weights and halve its profile. The product stays the same. That’s scale ambiguity.

> **推进 2** · 跟随列缩放、行归一化和重新拟合。

We rescale the columns to bring row sums close to one, then normalize each row to get P zero. With P zero fixed, we refit each gene by non-negative least squares on the original data. That puts our initial profiles, E zero, on the reference scale.

### 12 · Partial reference matching

> 指 T-cell 列，先看第 4 号成分，再看第 1 号成分。这里的「未匹配」不等于参考库中一定缺少这种细胞。

Which cell types do these profiles represent? We compare profiles using root mean square error, or RMSE. Lower means closer.

Components four and one both prefer the T-cell reference. Four is much closer, with an error of about three versus nearly twenty-seven.

We match mutual nearest neighbors first, then consider one-way matches. Each reference can be used only once. Four gets the T-cell match. One stays unmatched.

### 13 · Alternating solver

> 指向左下方高亮分支。

How does the solver handle component one?

### 14 · Alternating solver

> 先指目标函数的两项，再沿左侧循环图走一圈。

The first term measures reconstruction error across all components. The second keeps matched profiles close to their references. Component one has no such penalty.

We fix the proportions and fit the matched profiles first. Component one explains what’s left over, the residual. Then we fix the profiles, update the proportions, and repeat.

### 15 · Attention model

> 指向高亮的 Attention model 和右侧展开图。

Could that same unmatched component still learn from the references?

### 16 · Reference-aware attention

> 第一部分。指第一行 Query，沿这一行扫过 11 个输入。

Yes. Its query can attend to all eleven profiles, including six initial profiles and five matched references. Sixteen extra features encode the source and component ID.

> **推进 1** · 展开六行权重。

Each query assigns its own weights. Darker cells mean larger weights.

> **推进 2** · 等右侧六条谱更新。

We add each weighted combination to the corresponding initial profile and clip negative values to zero. That gives us six refined profiles.

### 17 · Shared projection

> 第一部分。先指真实比例，再指下方的打分结果。给听众一点时间看两条柱子的差别。

Can we estimate proportions directly from similarity? Let’s take dot products with the two profiles and normalize the scores.

We know this mixture is eighty percent A and twenty percent B. Yet we get almost fifty-fifty. Look at the arrows. A and B point in nearly the same direction, so the mixture looks similar to both.

> **推进 1** · 先说第一句，等箭头分开、色条稳定后再读出比例。

What if we change the coordinate system first?

In this ideal example, A and B now lie along separate axes. We can read the proportions directly from the mixture vector. Eighty percent A, twenty percent B.

> **推进 2** · 指右图两条路径经过的同一个 Fθ，再指两边的 P。

Why does this work? Both paths go through the same linear map. If the mixture is exactly eighty percent A plus twenty percent B, its projection is still that same combination of the projected profiles.

> **推进 3** · 公式只作定位，不逐项念。停留在两个训练阶段。

In practice, separation may be imperfect. Two trained networks use each batch’s refined profiles to build the map, F theta.

First, we train just those networks using approximate proportions from non-negative least squares. We also encourage the projected profiles to be orthogonal and have unit length. Then we train the full model jointly on true proportions and expression profiles.

### 18 · Cross-attention

> 第一部分。回到六个成分。三维向量是手算示例，避免说成模型的固定配置。

Back to our six components. Two learned linear maps give us one mixture query and six profile keys. We use three numbers per vector here to keep the example simple.

> **推进 1** · 指第一个点积，再指第三行的负分。

We take six dot products. The first gives us seven. The third gives us negative two.

> **推进 2** · 等负分归零、色条拼合，指向第一段。

We clip that negative score to zero. The remaining scores sum to twenty, so the first component gets seven out of twenty, or thirty-five percent. This bar shows one row of P hat.

> 交接 Evaluation。在本页说完下面这句，再翻到第 19 页。

How much does projection help on our test data? Let’s see what happens when we remove it.
