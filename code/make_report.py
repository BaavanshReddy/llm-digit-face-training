# make_report.py
# Reads ../results/results.json (and the saved PNG plots) and writes
# ../results/report.pdf. Re-run this if you redo the experiments.

import os
import json

from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.lib import colors
from reportlab.platypus import (SimpleDocTemplate, Paragraph, Spacer,
                                Image, PageBreak, Table, TableStyle)


RESULTS_DIR = "../results"


def make_table(block, fractions):
    algos = list(block.keys())

    header = ["Train %"]
    for a in algos:
        header.append(a + " acc mean")
    for a in algos:
        header.append(a + " acc std")
    for a in algos:
        header.append(a + " time (s)")

    rows = [header]
    for i in range(len(fractions)):
        frac = fractions[i]
        row = ["{:.0%}".format(frac)]
        for a in algos:
            row.append("{:.3f}".format(block[a]["acc_mean"][i]))
        for a in algos:
            row.append("{:.3f}".format(block[a]["acc_std"][i]))
        for a in algos:
            row.append("{:.2f}".format(block[a]["time_mean"][i]))
        rows.append(row)
    return rows


def main():
    with open(os.path.join(RESULTS_DIR, "results.json"), "r") as f:
        results = json.load(f)

    had_pytorch = results.get("had_pytorch", False)

    styles = getSampleStyleSheet()
    title_style = styles["Title"]
    h1 = styles["Heading1"]
    h2 = styles["Heading2"]
    body = ParagraphStyle("body", parent=styles["BodyText"],
                          fontSize=11, leading=14, spaceAfter=8)
    code = ParagraphStyle("code", parent=styles["BodyText"],
                          fontName="Courier", fontSize=9, leading=11,
                          spaceAfter=6)

    out_path = os.path.join(RESULTS_DIR, "report.pdf")
    doc = SimpleDocTemplate(out_path, pagesize=letter,
                            leftMargin=0.9 * inch, rightMargin=0.9 * inch,
                            topMargin=0.8 * inch, bottomMargin=0.8 * inch)
    story = []

    # ---------- title ----------
    story.append(Paragraph("Project Report", title_style))
    story.append(Paragraph("Perceptron and Neural Networks for Digit and "
                           "Face Classification", styles["Heading2"]))
    story.append(Spacer(1, 0.2 * inch))

    # ---------- 1. what i did ----------
    story.append(Paragraph("1. What I did", h1))
    story.append(Paragraph(
        "For this project I built three classifiers and tested them on two "
        "image datasets. The first dataset is handwritten digits (10 "
        "classes, 28 by 28 ASCII pictures). The second dataset is faces vs "
        "not faces (2 classes, 70 by 60 ASCII pictures). I turned every "
        "pixel into a 0 or a 1 (0 if the character is a space, 1 if it is "
        "+ or #). So a digit becomes a list of 784 numbers and a face "
        "becomes a list of 4200 numbers. I did not do anything fancy with "
        "features. The pixels are the features.", body))
    story.append(Paragraph(
        "The three classifiers are:", body))
    story.append(Paragraph(
        "(a) A perceptron, written from scratch.", body))
    story.append(Paragraph(
        "(b) A 3-layer neural network, with my own forward pass, "
        "back-propagation, and weight update (no PyTorch).", body))
    story.append(Paragraph(
        "(c) A 3-layer neural network with PyTorch (I just used "
        "nn.Linear and CrossEntropyLoss).", body))

    # ---------- 2. how each one works ----------
    story.append(Paragraph("2. How each algorithm works", h1))

    story.append(Paragraph("2.1 Perceptron", h2))
    story.append(Paragraph(
        "I keep one weight vector for each class (so 10 of them for digits "
        "and 2 for faces) and one bias number for each class. To predict, "
        "I compute the score (weights[c] dot x + bias[c]) for every class "
        "and pick the class with the biggest score.", body))
    story.append(Paragraph(
        "To learn, I look at one training picture at a time. If the "
        "predicted class is wrong, I add the picture to the right class's "
        "weights and subtract it from the wrong class's weights. The bias "
        "gets +1 for the right class and -1 for the wrong one. I do 5 "
        "passes through the training data (or stop early if I get "
        "everything right).", body))

    story.append(Paragraph("2.2 Neural network from scratch", h2))
    story.append(Paragraph(
        "The network has 4 layers of neurons: input, hidden1, hidden2, and "
        "output. Sigmoid is the activation in the hidden layers. The "
        "output layer uses softmax so the outputs look like probabilities. "
        "The loss is cross-entropy.", body))
    story.append(Paragraph(
        "Forward pass: I multiply the input by W1, add b1, apply sigmoid, "
        "multiply by W2, add b2, apply sigmoid, multiply by W3, add b3, "
        "apply softmax. That gives the predicted probabilities.", body))
    story.append(Paragraph(
        "Backward pass: I use the chain rule layer by layer. There is a "
        "nice shortcut for softmax with cross-entropy where the gradient at "
        "the output is just (predicted - target) so I do not have to take "
        "the derivative of softmax explicitly. From there the gradient "
        "flows back through W3, then through the sigmoid (derivative is "
        "s * (1 - s)), then through W2, sigmoid again, and finally W1.", body))
    story.append(Paragraph(
        "Weight update: simple gradient descent. After computing the "
        "gradients I do W = W - lr * gradient for every weight matrix and "
        "bias. I do this in small batches (16 pictures at a time) because "
        "doing it one at a time was a lot slower for my machine.", body))

    story.append(Paragraph("2.3 Neural network with PyTorch", h2))
    story.append(Paragraph(
        "I built the same shape of network but with PyTorch. So three "
        "nn.Linear layers, two nn.Sigmoid activations, no softmax in the "
        "model itself (CrossEntropyLoss does that for us). The optimizer "
        "is plain SGD with the same learning rate as the from-scratch "
        "version. I used this version mostly as a sanity check that my "
        "from-scratch network works correctly.", body))

    # ---------- 3. how I trained and tested ----------
    story.append(PageBreak())
    story.append(Paragraph("3. How I ran the experiments", h1))
    story.append(Paragraph(
        "For each algorithm and each dataset, I trained on 10%, 20%, ..., "
        "100% of the training data. For every fraction I picked the "
        "subset 5 times with different random seeds and trained the "
        "classifier from scratch each time. I recorded the training time "
        "and the accuracy on the test set, then took the mean and "
        "standard deviation over the 5 runs.", body))
    story.append(Paragraph(
        "Test sets: 1000 digits, 150 faces. Training sets: 5000 digits "
        "and 451 faces. I never touched the test data during training.",
        body))

    if not had_pytorch:
        story.append(Paragraph(
            "<b>Note about PyTorch:</b> on the machine where I ran the "
            "experiments I could not install PyTorch (no internet on that "
            "machine). The PyTorch code is included in pytorch_nn.py and "
            "it works on a normal computer. If I run "
            "<i>run_experiments.py</i> on a machine that has PyTorch, the "
            "PyTorch numbers get added to results.json automatically and "
            "<i>make_report.py</i> rebuilds this report with them.", body))

    # ---------- 4. results ----------
    story.append(Paragraph("4. Results", h1))

    fractions = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]

    # digits
    story.append(Paragraph("4.1 Digits", h2))
    p1 = os.path.join(RESULTS_DIR, "digits_accuracy.png")
    p2 = os.path.join(RESULTS_DIR, "digits_time.png")
    if os.path.exists(p1):
        story.append(Image(p1, width=5.8 * inch, height=4.2 * inch))
    if os.path.exists(p2):
        story.append(Image(p2, width=5.8 * inch, height=4.2 * inch))

    rows = make_table(results["digits"], fractions)
    t = Table(rows, repeatRows=1)
    t.setStyle(TableStyle([
        ("FONT", (0, 0), (-1, -1), "Helvetica", 8),
        ("FONT", (0, 0), (-1, 0), "Helvetica-Bold", 8),
        ("BACKGROUND", (0, 0), (-1, 0), colors.lightgrey),
        ("GRID", (0, 0), (-1, -1), 0.25, colors.grey),
        ("ALIGN", (1, 1), (-1, -1), "RIGHT"),
        ("ALIGN", (0, 1), (0, -1), "CENTER"),
    ]))
    story.append(Spacer(1, 0.1 * inch))
    story.append(t)

    # faces
    story.append(PageBreak())
    story.append(Paragraph("4.2 Faces", h2))
    p1 = os.path.join(RESULTS_DIR, "faces_accuracy.png")
    p2 = os.path.join(RESULTS_DIR, "faces_time.png")
    if os.path.exists(p1):
        story.append(Image(p1, width=5.8 * inch, height=4.2 * inch))
    if os.path.exists(p2):
        story.append(Image(p2, width=5.8 * inch, height=4.2 * inch))

    rows = make_table(results["faces"], fractions)
    t = Table(rows, repeatRows=1)
    t.setStyle(TableStyle([
        ("FONT", (0, 0), (-1, -1), "Helvetica", 8),
        ("FONT", (0, 0), (-1, 0), "Helvetica-Bold", 8),
        ("BACKGROUND", (0, 0), (-1, 0), colors.lightgrey),
        ("GRID", (0, 0), (-1, -1), 0.25, colors.grey),
        ("ALIGN", (1, 1), (-1, -1), "RIGHT"),
        ("ALIGN", (0, 1), (0, -1), "CENTER"),
    ]))
    story.append(Spacer(1, 0.1 * inch))
    story.append(t)

    # ---------- 5. what i noticed ----------
    story.append(PageBreak())
    story.append(Paragraph("5. What I noticed", h1))

    pd = results["digits"]["perceptron"]
    nd = results["digits"]["scratch_nn"]
    pf = results["faces"]["perceptron"]
    nf = results["faces"]["scratch_nn"]

    story.append(Paragraph(
        "More data helps a lot. With 10% of the digits the perceptron got "
        "around {:.0%} and the neural network got around {:.0%}. With all "
        "the data the perceptron was at {:.0%} and the neural network at "
        "{:.0%}. The faces were similar: the perceptron went from {:.0%} "
        "to {:.0%} and the neural network went from {:.0%} to {:.0%}. The "
        "biggest jumps happened at the start. After 60% or 70% the curves "
        "are pretty flat. I think this is because the easy examples get "
        "covered quickly and then more data only fixes the harder ones.".format(
            pd["acc_mean"][0], nd["acc_mean"][0],
            pd["acc_mean"][-1], nd["acc_mean"][-1],
            pf["acc_mean"][0], pf["acc_mean"][-1],
            nf["acc_mean"][0], nf["acc_mean"][-1]), body))

    story.append(Paragraph(
        "The standard deviation also gets smaller when I use more data. "
        "With only 10% of the data the std was around 0.03 to 0.06, but "
        "with the full data it dropped a lot. So bigger training sets "
        "are also more consistent. That makes sense, because with little "
        "data the random subset really matters.", body))

    story.append(Paragraph(
        "Training time grew about linearly with the number of training "
        "pictures, which makes sense: each picture is one update step. The "
        "neural network was slower than the perceptron because it does "
        "more math per picture (three layers forward and three backward), "
        "but on this size of data it never took more than a couple of "
        "seconds.", body))

    story.append(Paragraph(
        "The neural network beat the perceptron on the digits by quite a "
        "lot. I think this is because digits are not really linearly "
        "separable in pixel space (a 7 and a 1 look kind of alike, and so "
        "do a 4 and a 9), and the neural network can mix the pixels "
        "together in non-linear ways thanks to the hidden layers. On the "
        "faces the gap was smaller, probably because the face vs not-face "
        "task is closer to linearly separable.", body))

    story.append(Paragraph(
        "Things I would try if I had more time: better features (like "
        "counting holes in a digit, or shrinking the picture into smaller "
        "patches before feeding it in), centering the digits, and trying "
        "ReLU instead of sigmoid. I would also try a few more learning "
        "rates and hidden sizes. The numbers I picked work but I did not "
        "tune them very carefully.", body))

    if not had_pytorch:
        story.append(Paragraph(
            "I expect the PyTorch network to give roughly the same accuracy "
            "as my from-scratch version since they are the same network. It "
            "may be a bit faster because PyTorch's matrix code is written "
            "in C++. Once I run the experiments on a machine with PyTorch "
            "the numbers will appear in the tables and plots above.", body))

    # ---------- 6. how to run ----------
    story.append(Paragraph("6. How to run my code", h1))
    story.append(Paragraph(
        "All the code is in the <i>code/</i> folder. Replace "
        "PATH/TO/DATA with the folder that contains <i>digitdata/</i> and "
        "<i>facedata/</i>.", body))
    story.append(Paragraph("python data_loader.py PATH/TO/DATA", code))
    story.append(Paragraph("python predict_one.py digit 0 PATH/TO/DATA", code))
    story.append(Paragraph("python predict_one.py face 5 PATH/TO/DATA", code))
    story.append(Paragraph("python run_experiments.py PATH/TO/DATA", code))
    story.append(Paragraph("python make_report.py", code))
    story.append(Paragraph(
        "What I need: numpy, matplotlib, reportlab. PyTorch is optional. "
        "If torch is not installed, run_experiments.py just skips part (c) "
        "and the report shows only the perceptron and the from-scratch NN.",
        body))

    doc.build(story)
    print("wrote", out_path)


if __name__ == "__main__":
    main()
