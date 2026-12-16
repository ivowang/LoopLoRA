"""Optional editable Excel rendition of the two ten-series plots and paired tables."""

from argparse import ArgumentParser
from pathlib import Path

from .figure import COLORS, INK, MUTED
from .protocol import GRID, MIX, TASKS
from .report import LABELS, NAMES, read_series

MODES = MIX, "cl"
MARKS = ("triangle", "square", "circle", "diamond", "plus", "triangle",
         "square", "x", "circle", "star")


def plot(book, mode):
    chart = book.add_chart({"type": "line"})
    name = NAMES[mode]
    for i, color in enumerate(COLORS):
        line = dict(color=color, width=1.85)
        if i in (3, 4):
            line["dash_type"] = "dash" if i == 3 else "dot"
        chart.add_series(dict(name=[name, i+4, 0], categories=[name, 3, 1, 3, len(GRID)],
                              values=[name, i+4, 1, i+4, len(GRID)], line=line,
                              marker=dict(type=MARKS[i], size=6 if i != 3 else 8,
                                          fill=dict(color=color if i != 3 else "white"),
                                          border=dict(color=color))))
    font = dict(name="Arial", color=INK, size=10)
    chart.set_title(dict(name=name, name_font=dict(font, size=15, bold=True)))
    chart.set_size(dict(width=694, height=496))
    chart.set_legend(dict(position="bottom", font=dict(font, size=9)))
    chart.set_chartarea(dict(border=dict(none=True)))
    chart.set_x_axis(dict(name="Training examples seen", num_font=font, name_font=font,
                          line=dict(color="#CFDCE6"), label_position="low", position_axis="on_tick"))
    chart.set_y_axis(dict(name="Dev pass@1", min=0, max=1, major_unit=.2, num_format="0%",
                          major_gridlines=dict(visible=True, line=dict(color="#E0E8F1")),
                          line=dict(none=True), num_font=font, name_font=font))
    return chart


def create(folder, path):
    import xlsxwriter
    series = read_series(folder)
    with xlsxwriter.Workbook(str(path)) as book:
        book.set_properties(dict(title="CRG · Mixed LoRA 与串行 LoopLoRA", author="LoopLoRA"))
        def fmt(**options):
            return book.add_format(dict({"font_name": "Microsoft YaHei", "font_size": 10,
                                         "font_color": INK, "valign": "vcenter"}, **options))
        title = fmt(font_size=14, bold=True, bg_color=INK, font_color="white", indent=1)
        note = fmt(bg_color="#EDF4F8", font_color=MUTED, indent=1, text_wrap=True)
        hdr = fmt(bg_color="#116F71", font_color="white", align="center", bold=True)
        name = fmt(indent=1)
        rate = fmt(num_format="0.00%", align="center")
        count = fmt(num_format="0", align="center", font_color="#225D9B")
        delta = fmt(num_format="+0.00;-0.00;0.00", align="center")
        def total(mask):
            return fmt(num_format=mask, align="center", bg_color="#DEF1EE", bold=True)
        total_pct, total_n, total_d = total("0.00%"), total("0"), total("+0.00;-0.00;0.00")

        def sheet(label, charts=False):
            w = book.add_worksheet(label)
            w.set_landscape()
            w.set_paper(9)
            w.fit_to_pages(1, 1)
            w.set_margins(.25, .25, .32, .32)
            w.hide_gridlines(2)
            w.set_zoom(82 if charts else 95)
            w.set_default_row(21)
            w.set_column(0, len(GRID), 12)
            w.set_column(0, 0, 27)
            w.set_row(0, 34)
            if not charts:
                w.freeze_panes(4, 1)
            return w

        def header(w, r, label):
            w.write_row(r, 0, [label]+[f"{b//1000}k" for b in GRID], hdr)

        cover = sheet("图表", True)
        cover.set_column_pixels(0, 17, 80)
        cover.merge_range("A1:R1", "Ouro-1.4B Base    /    CRG 十任务学习曲线", title)
        cover.merge_range("A2:R2", "横轴为十个任务合计的训练样本暴露量，每档翻倍。16k 为完整一遍。每个模型评测同一套 2,560 道开发题。d = 4，seed = 101。", note)
        cover.merge_range("A4:I4", "同一次训练的十个检查点，每批含全部十项任务", hdr)
        cover.merge_range("J4:R4", "十次独立串行训练，每次完成十项后评测", hdr)
        for idx, mode in enumerate(MODES):
            w = sheet(NAMES[mode])
            w.merge_range("A1:K1", NAMES[mode]+"    /    Dev pass@1", title)
            w.merge_range("A2:K2", "上表分数来自下方答对题数。每项 256 题。修改蓝色计数后，图表和分数会随之更新。", note)
            header(w, 3, "任务")
            header(w, 16, "答对题数")
            for i, (t, label) in enumerate(zip(TASKS, LABELS, strict=True)):
                w.write(4+i, 0, label, name)
                w.write(17+i, 0, t, name)
                for j, b in enumerate(GRID, 1):
                    x = series[mode][b][t]/100
                    w.write_number(17+i, j, int(256*x), count)
                    w.write_formula(4+i, j, f"={chr(65+j)}{18+i}/256", rate, x)
            w.data_validation("B18:K27", dict(validate="integer", criteria="between", minimum=0, maximum=256))
            w.write(14, 0, "十任务平均", total_pct)
            w.write(27, 0, "答对总数", total_n)
            for j, b in enumerate(GRID, 1):
                col = chr(65+j)
                n = int(sum(series[mode][b].values())*256/100)
                w.write_formula(27, j, f"=SUM({col}18:{col}27)", total_n, n)
                w.write_formula(14, j, f"={col}28/2560", total_pct, n/2560)
            cover.insert_chart(4, 9*idx, plot(book, mode), dict(x_offset=10, y_offset=6))
        cover.merge_range("A24:R24", "两张图都可以在 Excel 中编辑。各任务的分数与原始计数见对应工作表，差值见最后一页。重复出现的训练样本重复计数。", note)
        cover.print_area("A1:R24")
        d = sheet("差值")
        d.merge_range("A1:K1", "串行 LoopLoRA 减 Mixed LoRA    /    百分点", title)
        d.merge_range("A2:K2", "正值表示串行得分较高，负值表示混合得分较高。差值由答对题数计算，均值按十项等权。", note)
        header(d, 3, "任务")
        for i, t in enumerate((*TASKS, None)):
            d.write(4+i, 0, t or "十任务平均", name if t else total_d)
            for j, b in enumerate(GRID, 1):
                cell = f"{chr(65+j)}{5+i}"
                formula = f"=('Sequential LoopLoRA'!{cell}-'Mixed LoRA'!{cell})*100"
                diffs = {k: series["cl"][b][k]-series[MIX][b][k] for k in TASKS}
                value = diffs[t] if t else sum(diffs.values())/10
                d.write_formula(4+i, j, formula, delta if t else total_d, value)
        d.conditional_format("B5:K14", dict(type="3_color_scale", min_type="min", max_type="max",
                                             mid_type="num", mid_value=0, min_color="#F8C9A8",
                                             mid_color="white", max_color="#77CFC4"))
        d.merge_range("A17:K18", "同一预算匹配各任务的样本和顺序、监督 token 数与全局更新数。两组在累计容量、优化器切换、损失权重和标定等方面仍有差异。", note)


if __name__ == "__main__":
    cli = ArgumentParser()
    cli.add_argument("report", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    create(args.report, args.output)
