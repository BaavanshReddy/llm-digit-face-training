"""Build report.pdf from results.json.

Reads results.json (the output of q2q3_run_all_stats.py) and writes
report.pdf in the same folder. If a classifier hasn't been run yet
(like PyTorch on a machine without torch installed), it shows '-' in
the tables and skips it in the plots.

Run:
    python3 make_report.py
"""

import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.lib import colors
from reportlab.platypus import (SimpleDocTemplate, Paragraph, Spacer,
                                Image, PageBreak, Table, TableStyle)


HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS_JSON = os.path.join(HERE, "results.json")
TEAM_JSON = os.path.join(HERE, "team_details.json")
OUT_PDF = os.path.join(HERE, "report.pdf")
FIG_DIR = os.path.join(HERE, "figs")
os.makedirs(FIG_DIR, exist_ok=True)


FRACTIONS = list(range(10, 101, 10))
PRETTY = {
    "perceptron_digits": "Perceptron",
    "scratch_digits":    "Scratch NN",
    "pytorch_digits":    "PyTorch NN",
    "perceptron_faces":  "Perceptron",
    "scratch_faces":     "Scratch NN",
    "pytorch_faces":     "PyTorch NN",
}


def has_block(results, key):
    return key in results and isinstance(results[key], list) and len(results[key]) > 0


def make_curve(results, dataset, kind, ylabel, fname, title):
    """kind = 'mean_error' or 'mean_train_time'"""
    plt.figure(figsize=(7, 5))
    keys = [f"perceptron_{dataset}", f"scratch_{dataset}", f"pytorch_{dataset}"]
    any_data = False
    for key in keys:
        if not has_block(results, key):
            continue
        rows = results[key]
        xs = [r["training_percent"] for r in rows]
        ys = [r[kind] for r in rows]
        if kind == "mean_error":
            yerr = [r["std_error"] for r in rows]
            plt.errorbar(xs, ys, yerr=yerr, marker="o", capsize=3, label=PRETTY[key])
        else:
            plt.plot(xs, ys, marker="s", label=PRETTY[key])
        any_data = True
    plt.xlabel("Training data used (%)")
    plt.ylabel(ylabel)
    plt.title(title)
    if kind == "mean_error":
        plt.ylim(0, 1)
    plt.grid(True, alpha=0.3)
    if any_data:
        plt.legend()
    plt.tight_layout()
    out = os.path.join(FIG_DIR, fname)
    plt.savefig(out, dpi=120)
    plt.close()
    return out


def num_table(results, dataset):
    keys = [f"perceptron_{dataset}", f"scratch_{dataset}", f"pytorch_{dataset}"]
    header = ["Train %",
              "Perc err", "Perc std", "Perc time",
              "Scratch err", "Scratch std", "Scratch time",
              "PyT err", "PyT std", "PyT time"]
    rows = [header]
    for i, frac in enumerate(FRACTIONS):
        row = ["{}%".format(frac)]
        for key in keys:
            if has_block(results, key):
                r = results[key][i]
                row.append("{:.3f}".format(r["mean_error"]))
                row.append("{:.3f}".format(r["std_error"]))
                row.append("{:.3f}".format(r["mean_train_time"]))
            else:
                row.extend(["-", "-", "-"])
        rows.append(row)
    return rows


def main():
    with open(RESULTS_JSON) as f:
        results = json.load(f)
    with open(TEAM_JSON) as f:
        team = json.load(f)

    # build the figures
    fig_d_err = make_curve(results, "digits", "mean_error",
                           "Mean test error",
                           "digits_error.png",
                           "Digits: mean test error vs training fraction")
    fig_d_time = make_curve(results, "digits", "mean_train_time",
                            "Mean training time (s)",
                            "digits_time.png",
                            "Digits: mean training time vs training fraction")
    fig_f_err = make_curve(results, "faces", "mean_error",
                           "Mean test error",
                           "faces_error.png",
                           "Faces: mean test error vs training fraction")
    fig_f_time = make_curve(results, "faces", "mean_train_time",
                            "Mean training time (s)",
                            "faces_time.png",
                            "Faces: mean training time vs training fraction")

    # styles
    styles = getSampleStyleSheet()
    title_style = styles["Title"]
    h1 = styles["Heading1"]
    h2 = styles["Heading2"]
    body = ParagraphStyle("body", parent=styles["BodyText"],
                          fontSize=11, leading=14, spaceAfter=8)
    code = ParagraphStyle("code", parent=styles["BodyText"],
                          fontName="Courier", fontSize=9, leading=11,
                          spaceAfter=6)

    doc = SimpleDocTemplate(OUT_PDF, pagesize=letter,
                            leftMargin=0.9 * inch, rightMargin=0.9 * inch,
                            topMargin=0.8 * inch, bottomMargin=0.8 * inch)
    story = []

    # ---------- title ----------
    story.append(Paragraph("CS 440 Final Project Report", title_style))
    story.append(Paragraph("Face and Digit Classification", h2))
    story.append(Spacer(1, 0.15 * inch))

    # ---------- 1. team ----------
    story.append(Paragraph("1. Team", h1))
    members = list(zip(team["names"], team["netids"]))
    team_lines = ", ".join("{} ({})".format(n, i) for n, i in members)
    story.append(Paragraph(team_lines, body))

    # ---------- 2. what we did ----------
    story.append(Paragraph("2. What we did", h1))
    story.append(Paragraph(
        "We built three classifiers and tested them on two datasets. "
        "The first dataset is handwritten digits (10 classes, 28 by 28 "
        "pictures). The second one is faces vs not faces (2 classes, "
        "70 by 60 pictures). Each pixel is just 0 or 1: 0 if the "
        "character is a space, 1 if it is a + or a #. So a digit "
        "picture turns into a list of 784 numbers and a face turns "
        "into a list of 4200 numbers. We did not do anything fancy "
        "with features. The pixels are the features.", body))
    story.append(Paragraph("The three classifiers are:", body))
    story.append(Paragraph(
        "(a) A perceptron, written from scratch.", body))
    story.append(Paragraph(
        "(b) A 3 layer neural network, also from scratch (no PyTorch). "
        "We did the forward pass, the back-propagation, and the weight "
        "updates ourselves with numpy.", body))
    story.append(Paragraph(
        "(c) A 3 layer neural network with PyTorch. Same shape, but we "
        "let PyTorch do the gradients and updates for us.", body))

    # ---------- 3. how each one works ----------
    story.append(Paragraph("3. How each algorithm works", h1))

    story.append(Paragraph("3.1 Perceptron", h2))
    story.append(Paragraph(
        "We keep one weight vector for every class (10 of them for "
        "digits, 2 for faces) and one bias for each class. To predict, "
        "we compute w_y . x + b_y for every class y and pick the class "
        "with the biggest score.", body))
    story.append(Paragraph(
        "To learn, we look at one training picture at a time. If the "
        "guess is right, we don't change anything. If it's wrong, we "
        "push the right class up and the wrong class down:", body))
    story.append(Paragraph(
        "&nbsp;&nbsp;w_true += x,&nbsp;&nbsp;b_true += 1<br/>"
        "&nbsp;&nbsp;w_pred -= x,&nbsp;&nbsp;b_pred -= 1", body))
    story.append(Paragraph(
        "We do up to 3 passes over the training data. If a whole pass "
        "goes by without a single mistake, we stop early.", body))

    story.append(Paragraph("3.2 Neural network from scratch", h2))
    story.append(Paragraph(
        "The network has 4 layers of neurons: input, hidden1 (128), "
        "hidden2 (64), output. We use ReLU in the hidden layers (which "
        "just means \"if it's negative make it 0, else keep it\") and "
        "softmax at the output. The loss is cross-entropy.", body))
    story.append(Paragraph(
        "<b>Forward pass.</b> We send the input X through three linear "
        "layers with a ReLU between each one. The last layer goes "
        "through softmax so the outputs look like probabilities:", body))
    story.append(Paragraph(
        "&nbsp;&nbsp;z1 = X W1 + b1,&nbsp;&nbsp;a1 = ReLU(z1)<br/>"
        "&nbsp;&nbsp;z2 = a1 W2 + b2,&nbsp;&nbsp;a2 = ReLU(z2)<br/>"
        "&nbsp;&nbsp;z3 = a2 W3 + b3,&nbsp;&nbsp;y_hat = softmax(z3)", body))
    story.append(Paragraph(
        "<b>Backward pass (chain rule).</b> Softmax with cross-entropy "
        "has a really nice trick: the gradient at the output is just "
        "(predicted - target). So we don't have to take the derivative "
        "of softmax by hand. The gradient then flows back through the "
        "network like this:", body))
    story.append(Paragraph(
        "&nbsp;&nbsp;dz3 = (y_hat - y_onehot) / N<br/>"
        "&nbsp;&nbsp;dW3 = a2.T @ dz3,&nbsp;&nbsp;db3 = sum(dz3)<br/>"
        "&nbsp;&nbsp;da2 = dz3 @ W3.T,&nbsp;&nbsp;dz2 = da2 * (z2 &gt; 0)<br/>"
        "&nbsp;&nbsp;dW2 = a1.T @ dz2,&nbsp;&nbsp;db2 = sum(dz2)<br/>"
        "&nbsp;&nbsp;da1 = dz2 @ W2.T,&nbsp;&nbsp;dz1 = da1 * (z1 &gt; 0)<br/>"
        "&nbsp;&nbsp;dW1 = X.T @ dz1,&nbsp;&nbsp;db1 = sum(dz1)", body))
    story.append(Paragraph(
        "Here N is the batch size and (z &gt; 0) is the ReLU "
        "derivative (it's 1 if z is positive and 0 otherwise).", body))
    story.append(Paragraph(
        "<b>Weight update.</b> Plain SGD: W = W - lr * dW. We do this "
        "in mini-batches of 32 pictures because going one at a time "
        "was way slower and the gradient was noisier.", body))
    story.append(Paragraph(
        "<b>Weight init.</b> We use small random Gaussian numbers "
        "scaled by sqrt(1 / fan_in) so the activations don't blow up "
        "at the start. When we tried scale 0.1 instead, the network "
        "barely learned anything, so the scaling really matters.", body))

    story.append(Paragraph("3.3 Neural network with PyTorch", h2))
    story.append(Paragraph(
        "Same layer sizes (128, 64) but built with nn.Linear and "
        "nn.ReLU. The loss is nn.CrossEntropyLoss (so we don't put a "
        "softmax in the model itself, the loss does that for us). The "
        "optimizer is Adam with learning rate 1e-3, which is the "
        "default. We use a DataLoader to do the batching for us.", body))

    # ---------- 4. how we ran the experiments ----------
    story.append(PageBreak())
    story.append(Paragraph("4. How we ran the experiments", h1))
    story.append(Paragraph(
        "For each classifier and each dataset, we trained on 10%, 20%, "
        "30%, ..., 100% of the training set. For every fraction we "
        "picked the random subset 5 times with different seeds and "
        "trained a fresh classifier each time. We saved the training "
        "time and the test accuracy for each run, then took the mean "
        "and the standard deviation.", body))
    story.append(Paragraph(
        "Test sets: 1000 digit pictures and 150 face pictures. "
        "Training pools: 5000 digits and 451 faces. We never looked "
        "at the test data during training.", body))

    story.append(Paragraph("4.1 Hyperparameters", h2))
    hp_rows = [
        ["Classifier", "Hidden", "Activation", "Optimizer", "LR", "Epochs", "Batch"],
        ["Perceptron",          "-",       "-",     "perceptron rule", "-",     "3 (max)", "1"],
        ["Scratch NN (digits)", "128, 64", "ReLU",  "SGD",             "0.01",  "20",      "32"],
        ["Scratch NN (faces)",  "128, 64", "ReLU",  "SGD",             "0.01",  "20",      "32"],
        ["PyTorch NN (digits)", "128, 64", "ReLU",  "Adam",            "1e-3",  "20",      "32"],
        ["PyTorch NN (faces)",  "128, 64", "ReLU",  "Adam",            "1e-3",  "20",      "32"],
    ]
    t = Table(hp_rows, repeatRows=1)
    t.setStyle(TableStyle([
        ("FONT", (0, 0), (-1, -1), "Helvetica", 9),
        ("FONT", (0, 0), (-1, 0), "Helvetica-Bold", 9),
        ("BACKGROUND", (0, 0), (-1, 0), colors.lightgrey),
        ("GRID", (0, 0), (-1, -1), 0.25, colors.grey),
        ("ALIGN", (1, 1), (-1, -1), "CENTER"),
    ]))
    story.append(t)
    story.append(Spacer(1, 0.1 * inch))
    story.append(Paragraph(
        "We tried a couple of learning rates and 0.01 worked fine for "
        "the scratch NN once we switched to ReLU and the better weight "
        "init. For PyTorch we just kept the Adam default.", body))

    # ---------- 5. results ----------
    story.append(PageBreak())
    story.append(Paragraph("5. Results", h1))

    story.append(Paragraph("5.1 Digits", h2))
    story.append(Image(fig_d_err, width=5.8 * inch, height=4.2 * inch))
    story.append(Image(fig_d_time, width=5.8 * inch, height=4.2 * inch))
    rows = num_table(results, "digits")
    t = Table(rows, repeatRows=1)
    t.setStyle(TableStyle([
        ("FONT", (0, 0), (-1, -1), "Helvetica", 7.5),
        ("FONT", (0, 0), (-1, 0), "Helvetica-Bold", 7.5),
        ("BACKGROUND", (0, 0), (-1, 0), colors.lightgrey),
        ("GRID", (0, 0), (-1, -1), 0.25, colors.grey),
        ("ALIGN", (1, 1), (-1, -1), "RIGHT"),
        ("ALIGN", (0, 1), (0, -1), "CENTER"),
    ]))
    story.append(Spacer(1, 0.1 * inch))
    story.append(t)

    story.append(PageBreak())
    story.append(Paragraph("5.2 Faces", h2))
    story.append(Image(fig_f_err, width=5.8 * inch, height=4.2 * inch))
    story.append(Image(fig_f_time, width=5.8 * inch, height=4.2 * inch))
    rows = num_table(results, "faces")
    t = Table(rows, repeatRows=1)
    t.setStyle(TableStyle([
        ("FONT", (0, 0), (-1, -1), "Helvetica", 7.5),
        ("FONT", (0, 0), (-1, 0), "Helvetica-Bold", 7.5),
        ("BACKGROUND", (0, 0), (-1, 0), colors.lightgrey),
        ("GRID", (0, 0), (-1, -1), 0.25, colors.grey),
        ("ALIGN", (1, 1), (-1, -1), "RIGHT"),
        ("ALIGN", (0, 1), (0, -1), "CENTER"),
    ]))
    story.append(Spacer(1, 0.1 * inch))
    story.append(t)

    # ---------- 6. discussion ----------
    story.append(PageBreak())
    story.append(Paragraph("6. What we noticed", h1))

    pd = results.get("perceptron_digits")
    sd = results.get("scratch_digits")
    pf = results.get("perceptron_faces")
    sf = results.get("scratch_faces")

    def _last_acc(block):
        return block[-1]["mean_accuracy"] if block else None
    def _first_acc(block):
        return block[0]["mean_accuracy"] if block else None

    story.append(Paragraph(
        "<b>More data helps a lot.</b> "
        "On the digits, the perceptron started at about {:.0%} accuracy "
        "with only 10% of the training data and finished at about "
        "{:.0%} with all of it. The scratch neural network started at "
        "{:.0%} and ended at {:.0%}. On the faces, the perceptron went "
        "from {:.0%} to {:.0%}, and the scratch NN went from {:.0%} to "
        "{:.0%}.".format(
            _first_acc(pd), _last_acc(pd),
            _first_acc(sd), _last_acc(sd),
            _first_acc(pf), _last_acc(pf),
            _first_acc(sf), _last_acc(sf)), body))
    story.append(Paragraph(
        "Most of the improvement comes early. Going from 10% to 30% "
        "data gives a bigger jump than going from 80% to 100%. We "
        "think this is because the easy examples get learned fast, "
        "and after that more data only helps a little because the "
        "model is already close to its ceiling for these features.",
        body))

    story.append(Paragraph(
        "<b>The standard deviation gets smaller too.</b> "
        "When we used only 10% of the data, the std of the test error "
        "was big (around 0.03 to 0.06), so which 10% we got really "
        "mattered. With all the data, the std drops a lot. So bigger "
        "training sets are not just more accurate on average, they're "
        "also more reliable.", body))

    story.append(Paragraph(
        "<b>Time grows about linearly with data.</b> "
        "Each picture is one step (or a small piece of one for the "
        "NN), so adding more pictures adds proportionally more work. "
        "The perceptron is the fastest by a lot, because each update "
        "is just a couple of vector adds and subtracts. The NN is "
        "slower because every batch needs three forward and three "
        "backward matrix multiplies. But on this size of data the NN "
        "still finishes in about a second on most fractions.", body))

    story.append(Paragraph(
        "<b>The neural network beats the perceptron, but not by the "
        "same amount on both datasets.</b> "
        "On digits the gap is pretty big at full data (perceptron is "
        "around {:.0%}, scratch NN is around {:.0%}). On faces the gap "
        "is smaller. We think this is because face vs not-face is "
        "closer to a linear problem in pixel space, so the perceptron "
        "can almost solve it with one line. Digits aren't linearly "
        "separable: a 4 looks kind of like a 9, and a 1 looks kind of "
        "like a 7. The hidden layers in the NN can mix the pixels "
        "together in non-linear ways and that helps a lot.".format(
            _last_acc(pd), _last_acc(sd)), body))

    story.append(Paragraph(
        "<b>Stuff we tried and learned.</b> "
        "When we first wrote the scratch NN with sigmoid and small "
        "weights (scaled by 0.1), it would barely learn anything (test "
        "accuracy stuck near 50%). Switching to ReLU and using "
        "sqrt(1/fan_in) for the weight init fixed that. We think with "
        "sigmoid the gradients were getting too small (called "
        "\"vanishing gradients\") and the network couldn't make "
        "progress. ReLU does not have that problem because its "
        "derivative is just 0 or 1.", body))

    if not has_block(results, "pytorch_digits") or not has_block(results, "pytorch_faces"):
        story.append(Paragraph(
            "<b>About PyTorch.</b> The PyTorch experiments are not in "
            "this version of the report because PyTorch wasn't "
            "installed on the machine where we generated the numbers. "
            "The PyTorch code is in q1c_neural_net_pytorch_digits.py "
            "and q1c_neural_net_pytorch_faces.py. After we run "
            "q2q3_run_all_stats.py on a machine with torch installed, "
            "results.json picks up the PyTorch numbers and re-running "
            "make_report.py rebuilds this report with the third row in "
            "every plot and table. We expect the PyTorch NN to be "
            "around the same accuracy as our scratch NN since it's the "
            "same architecture, maybe a little better because Adam is "
            "a smarter optimizer than plain SGD.", body))

    # ---------- 7. how to reproduce ----------
    story.append(Paragraph("7. How to reproduce", h1))
    story.append(Paragraph(
        "Open a terminal in the folder that has the digitdata/ and "
        "facedata/ folders. Then run:", body))
    story.append(Paragraph("python3 q1a_perceptron_digits.py 100", code))
    story.append(Paragraph("python3 q1a_perceptron_faces.py 100", code))
    story.append(Paragraph("python3 q1b_neural_net_scratch_digits.py 100", code))
    story.append(Paragraph("python3 q1b_neural_net_scratch_faces.py 100", code))
    story.append(Paragraph("python3 q1c_neural_net_pytorch_digits.py 100", code))
    story.append(Paragraph("python3 q1c_neural_net_pytorch_faces.py 100", code))
    story.append(Paragraph("python3 q2q3_run_all_stats.py -o results.json", code))
    story.append(Paragraph("python3 make_report.py", code))
    story.append(Paragraph(
        "What you need: numpy, matplotlib, reportlab. PyTorch is only "
        "needed for part 1c.", body))

    # ---------- 8. external resources ----------
    story.append(Paragraph("8. External resources", h1))
    story.append(Paragraph(
        "We looked at the CS 440 lecture notes for the perceptron and "
        "for back-propagation. We also looked at the official PyTorch "
        "docs for nn.Linear, nn.CrossEntropyLoss, and torch.optim.Adam. "
        "We did not copy any code from outside.", body))

    doc.build(story)
    print("wrote", OUT_PDF)


if __name__ == "__main__":
    main()
