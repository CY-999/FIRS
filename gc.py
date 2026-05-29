import os
import re
import argparse
import pandas as pd
import matplotlib.pyplot as plt


def parse_alpha_from_folder(folder_name: str):
    """
    解析类似：
      alpha_01  -> 0.1
      alpha_03  -> 0.3
      alpha_06  -> 0.6
      alpha_003 -> 0.03
      alpha_1   -> 1.0
    规则：取 alpha_ 后面的数字串 digits
      - 若 digits 以 '0' 开头：alpha = float('0.' + digits[1:])
      - 否则：alpha = float(digits)
    """
    m = re.match(r"^alpha_(\d+)$", folder_name)
    if not m:
        return None

    digits = m.group(1)
    if digits.startswith("0"):
        # 去掉恰好一个前导0，保留后续位数作为小数部分
        frac = digits[1:]
        if frac == "":
            return 0.0
        return float("0." + frac)
    else:
        return float(digits)


def extract_accuracy(csv_path: str, mode: str = "last"):
    """
    从 csv 里取 accuracy 列：
      mode=last -> 取最后一行
      mode=mean -> 取均值
    """
    df = pd.read_csv(csv_path)
    if "accuracy" not in df.columns:
        raise ValueError(f"{csv_path} 中没有 accuracy 列，实际列为：{list(df.columns)}")

    s = df["accuracy"].dropna()
    if len(s) == 0:
        raise ValueError(f"{csv_path} 的 accuracy 列为空/全是 NaN")

    if mode == "mean":
        return float(s.mean())
    return float(s.iloc[-1])


def main():
    parser = argparse.ArgumentParser(
        description="Summarize ACC/ASR over different alpha_* folders and plot comparison figures."
    )
    parser.add_argument("--root", type=str, default="D:\\桌面\\fsdownload\\alpha001_003_01_03_06_1", help="包含 alpha_* 文件夹的根目录（默认当前目录）")
    parser.add_argument("--out", type=str, default="alpha_plots", help="输出目录（默认 alpha_plots）")
    parser.add_argument("--mode", type=str, choices=["last", "mean"], default="last",
                        help="如何从每个 CSV 中取 accuracy（last=最后一行，mean=均值）")
    parser.add_argument("--save_single_col", action="store_true",
                        help="是否额外保存每个文件夹提取后的单列 accuracy 文件，方便核对")
    args = parser.parse_args()

    root_dir = os.path.abspath(args.root)
    out_dir = os.path.abspath(args.out)
    os.makedirs(out_dir, exist_ok=True)

    rows = []

    for name in os.listdir(root_dir):
        folder_path = os.path.join(root_dir, name)
        if not os.path.isdir(folder_path):
            continue

        alpha_val = parse_alpha_from_folder(name)
        if alpha_val is None:
            continue  # 只处理 alpha_* 文件夹

        acc_csv = os.path.join(folder_path, "test_result.csv")
        asr_csv = os.path.join(folder_path, "posiontest_result.csv")

        # 有些实验可能缺文件，跳过但给提示
        if not os.path.exists(acc_csv):
            print(f"[跳过] {name}: 缺少 test_result.csv")
            continue
        if not os.path.exists(asr_csv):
            print(f"[跳过] {name}: 缺少 posiontest_result.csv")
            continue

        try:
            acc = extract_accuracy(acc_csv, mode=args.mode)
            asr = extract_accuracy(asr_csv, mode=args.mode)
        except Exception as e:
            print(f"[错误] 处理 {name} 失败：{e}")
            continue

        rows.append({"folder": name, "alpha": alpha_val, "acc": acc, "asr": asr})

        # 可选：保存单列文件，便于核对
        if args.save_single_col:
            # 保存 ACC 单列
            df_acc = pd.read_csv(acc_csv)
            df_acc_out = df_acc[["accuracy"]].copy()
            df_acc_out.to_csv(os.path.join(out_dir, f"{name}_test_result_acc_only.csv"), index=False)

            # 保存 ASR 单列
            df_asr = pd.read_csv(asr_csv)
            df_asr_out = df_asr[["accuracy"]].copy()
            df_asr_out.to_csv(os.path.join(out_dir, f"{name}_posiontest_result_asr_only.csv"), index=False)

    if not rows:
        print("[结束] 没有找到可用的 alpha_* 文件夹或 CSV 文件。")
        return

    summary = pd.DataFrame(rows).sort_values(by="alpha", ascending=True).reset_index(drop=True)

    # 保存汇总表
    summary_path = os.path.join(out_dir, "alpha_summary.csv")
    summary.to_csv(summary_path, index=False)
    print(f"[保存] 汇总表：{summary_path}")

    # ========= 画图：ACC vs alpha =========
    plt.figure()
    plt.plot(summary["alpha"], summary["acc"], marker="o")
    plt.xlabel("alpha")
    plt.ylabel("ACC (test_result.csv accuracy)")
    plt.title("ACC vs alpha")
    plt.grid(True, linestyle="--", linewidth=0.5)
    acc_fig = os.path.join(out_dir, "acc_vs_alpha.png")
    plt.savefig(acc_fig, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"[保存] 图：{acc_fig}")

    # ========= 画图：ASR vs alpha =========
    plt.figure()
    plt.plot(summary["alpha"], summary["asr"], marker="o")
    plt.xlabel("alpha")
    plt.ylabel("ASR (posiontest_result.csv accuracy)")
    plt.title("ASR vs alpha")
    plt.grid(True, linestyle="--", linewidth=0.5)
    asr_fig = os.path.join(out_dir, "asr_vs_alpha.png")
    plt.savefig(asr_fig, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"[保存] 图：{asr_fig}")

    # 也把结果打印出来方便你快速看
    print("\n===== Summary (sorted by alpha) =====")
    print(summary[["alpha", "acc", "asr", "folder"]].to_string(index=False))


if __name__ == "__main__":
    main()
