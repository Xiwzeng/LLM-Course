"""Render the test comparison, retrieval gate and supplementary experiment figures."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
from matplotlib import font_manager, pyplot as plt
from matplotlib.ticker import PercentFormatter


EVALUATION = Path(__file__).parent / 'evaluation'
COLORS = ('#64748b', '#287d73', '#4962b3')
MODE_LABELS = {'legacy': '原项目基线', 'vector': '纯向量', 'hybrid': '图谱融合'}


def compare(metrics, output):
    figure, axes = plt.subplots(1, 2, figsize=(10.2, 4.5), layout='constrained', sharey=True)
    for axis, title, group in zip(axes, ('各自适用范围', '共同单轮范围'), (None, 'common_single_turn'), strict=True):
        for index, (mode, label) in enumerate(MODE_LABELS.items()):
            summary = metrics['modes'][mode]
            summary = summary['groups'][group] if group else summary['overall']
            score = summary['accuracy']
            value = score['value']
            axis.bar(index, value, color=COLORS[index], width=0.56)
            axis.text(index, value + 0.028, f"{score['numerator']}/{score['denominator']}", ha='center')
        axis.set(xticks=range(3), xticklabels=list(MODE_LABELS.values()), title=title, ylim=(0, 1.12))
        axis.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
        axis.yaxis.set_major_formatter(PercentFormatter(1))
        axis.yaxis.grid(alpha=0.23)
        axis.set_axisbelow(True)
        axis.spines[['top', 'right']].set_visible(False)
    axes[0].set_ylabel('答案准确率')
    figure.suptitle('固定测试集的三组答案准确率', fontweight='bold')
    figure.savefig(output, dpi=180, facecolor='white')
    plt.close(figure)


def plot_gate(gate, output):
    rows = gate['rows']
    distances = [row['max_distance'] for row in rows]
    figure, axis = plt.subplots(figsize=(8.7, 4.8), layout='constrained')
    axis.step(distances, [row['gold_hits'] / gate['answerable_n'] for row in rows], where='post',
              label=f"金标证据命中率（{gate['answerable_n']} 题）", color=COLORS[1], linewidth=2.3)
    axis.step(distances, [row['refusal_recall'] for row in rows], where='post',
              label=f"空召回拒答召回率（{gate['missing_n']} 题）", color=COLORS[2], linestyle='--', linewidth=2)
    axis.plot(distances, [row['refusal_precision'] for row in rows], marker='o', markersize=3.5,
              label='空召回拒答精确率', color='#bb682d', linewidth=1.6)
    cutoff = gate['production_max_distance']
    axis.axvline(cutoff, color='#737b8a', linestyle=':', linewidth=1.5, label=f'当前阈值 {cutoff:.2f}')
    axis.set(xlabel='最大余弦距离', ylim=(-0.04, 1.07), title='开发集上的证据筛选与空召回拒答')
    axis.yaxis.set_major_formatter(PercentFormatter(1))
    axis.grid(alpha=0.23)
    axis.set_axisbelow(True)
    axis.spines[['top', 'right']].set_visible(False)
    axis.legend(loc='center left', bbox_to_anchor=(1.01, 0.5), frameon=False)
    figure.savefig(output, dpi=180, facecolor='white')
    plt.close(figure)


def plot_evidence_flow(runs, output):
    stages = {
        'gold_in_top10': '首轮向量 Top-10 命中',
        'gold_selected': '生成上下文保留',
        'gold_cited': '最终回答引用',
        'correct': '回答通过整题判分',
    }
    figure, axis = plt.subplots(figsize=(9.3, 4.8), layout='constrained')
    for mode, color, offset in zip(('vector', 'hybrid'), COLORS[1:], (-0.18, 0.18), strict=True):
        run = runs[mode]
        size = run['case_count']
        values = [run[key] for key in stages]
        positions = [index + offset for index in range(len(stages))]
        axis.barh(positions, values, height=0.29, color=color, label=f'{MODE_LABELS[mode]}（n = {size}）')
        for position, value in zip(positions, values, strict=True):
            axis.text(value + 0.10, position, f'{value}/{size}', va='center')
    largest = max(run['case_count'] for run in runs.values())
    axis.set(yticks=range(len(stages)), yticklabels=list(stages.values()), xlim=(0, largest + 0.8),
             xticks=range(largest + 1), xlabel='题数')
    axis.invert_yaxis()
    axis.spines[['top', 'right', 'left']].set_visible(False)
    axis.xaxis.grid(alpha=0.22)
    axis.set_axisbelow(True)
    axis.legend(loc='lower right', frameon=False)
    figure.suptitle('固定测试集的证据流转', fontweight='bold')
    figure.supxlabel('两组使用同一批带百科金标的题。前三项按至少一个金标 ID 计题，答对按整题判分。', fontsize=9)
    figure.savefig(output, dpi=180, facecolor='white')
    plt.close(figure)


def plot_query_comparison(comparison, output):
    size = comparison['case_count']
    modes = {'raw': '原问句直检', 'session': '实际会话流程', 'annotated': '标注独立问句'}
    figure, axis = plt.subplots(figsize=(8.1, 4.4), layout='constrained')
    values = [comparison['gold_selected'][mode] for mode in modes]
    axis.bar(range(len(modes)), values, color=COLORS, width=0.52)
    for index, value in enumerate(values):
        axis.text(index, value + 0.10, f'{value}/{size}', ha='center', fontweight='bold')
    axis.set(xticks=range(len(modes)), xticklabels=[f'{label}\n（n = {size}）' for label in modes.values()],
             ylim=(0, size + 0.5), yticks=range(size + 1), ylabel='筛选后保留金标的题数')
    axis.spines[['top', 'right']].set_visible(False)
    axis.yaxis.grid(alpha=0.22)
    axis.set_axisbelow(True)
    figure.suptitle('开发集三种会话检索输入对照', fontweight='bold')
    figure.supxlabel('各组使用同一批开发题及相同检索配置。筛选后的证据含至少一个金标 ID 即计 1 题。', fontsize=9)
    figure.savefig(output, dpi=180, facecolor='white')
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--metrics', type=Path, default=EVALUATION / 'stage6_metrics.json')
    parser.add_argument('--rag-run', type=Path, default=EVALUATION / 'stage6_rag.json')
    parser.add_argument('--supplement', type=Path, help='Supplementary results from rag.analyze_experiments.')
    parser.add_argument('--output-dir', type=Path, default=EVALUATION)
    parser.add_argument('--font', type=Path, default=Path('C:/Windows/Fonts/msyh.ttc'))
    args = parser.parse_args()
    font_manager.fontManager.addfont(args.font)
    font = font_manager.FontProperties(fname=args.font)
    matplotlib.rcParams.update({'font.family': font.get_name(), 'font.size': 10, 'axes.unicode_minus': False})
    args.output_dir.mkdir(parents=True, exist_ok=True)
    metrics = json.loads(args.metrics.read_text(encoding='utf-8'))
    gate = json.loads(args.rag_run.read_text(encoding='utf-8'))['development_gate']
    compare(metrics, args.output_dir / 'stage6_accuracy.png')
    plot_gate(gate, args.output_dir / 'stage6_threshold.png')
    if args.supplement:
        supplement = json.loads(args.supplement.read_text(encoding='utf-8'))
        plot_evidence_flow(supplement['fixed_test_archive_analysis']['retrieval'],
                           args.output_dir / 'stage6_evidence_flow.png')
        plot_query_comparison(supplement['development_query_comparison'], args.output_dir / 'stage6_query_comparison.png')


if __name__ == '__main__':
    main()
