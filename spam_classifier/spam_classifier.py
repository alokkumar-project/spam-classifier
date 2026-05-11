from alok_rnn import RNN
import tkinter as tk
from tkinter import messagebox
from tkinter.scrolledtext import ScrolledText
from tkinter import PhotoImage
import threading
import pickle
import numpy as np
import pandas as pd




data = pd.read_csv('spam.csv')

spam_data = data[
    data['Category'] == 'spam'
]

ham_data = data[
    data['Category'] == 'ham'
]

ham_sample = ham_data.sample(
    n=len(spam_data),
    random_state=42
)

balanced_data = pd.concat(
    [spam_data,ham_sample]
)

balanced_data = balanced_data.sample(
    frac=1,
    random_state=42
).reset_index(drop=True)

y_train = balanced_data[
    'Category'
].map(
    {'spam':1,'ham':0}
)


rnn = RNN(
    dataset=balanced_data,
    y_train=y_train,
    nueron=[32,16,1],
    epoch=1,
    learning_rate=0.01
)



def load_trained_model(
    model,
    filename='spam_rnn.pkl'
):

    with open(filename,'rb') as f:

        model_parameters = pickle.load(f)

    model.rnn_weights = (
        model_parameters['rnn_weights']
    )

    model.hidden_weights = (
        model_parameters['hidden_weights']
    )

    model.rnn_bais = (
        model_parameters['rnn_bais']
    )

    model.weights = (
        model_parameters['weights']
    )

    model.bais = (
        model_parameters['bais']
    )

    model.rnn_nueron = (
        model_parameters['rnn_nueron']
    )

    model.stop_words = (
        model_parameters['stop_words']
    )

    print("Model Loaded Successfully")


load_trained_model(rnn)



root = tk.Tk()

root.title("Alok AI Spam Detector")

root.geometry("1000x700")

root.configure(bg="#0f172a")
icon_image = PhotoImage(file="rob.png")
root.iconphoto(True,icon_image)




title = tk.Label(

    root,

    text="RNN Spam Detector",

    font=("Helvetica",30,"bold"),

    fg="#38bdf8",

    bg="#0f172a"
)

title.pack(pady=20)



desc = tk.Label(

    root,

    text="Type your message below",

    font=("Helvetica",14),

    fg="white",

    bg="#0f172a"
)

desc.pack()



input_box = tk.Text(

    root,

    width=70,

    height=15,

    font=("Helvetica",16),

    bg="#1e293b",

    fg="white",

    insertbackground="white",

    relief="flat",

    bd=5
)

input_box.pack(pady=30)



def rounded_button(
    parent,
    text,
    command,
    color,
    hover
):

    button = tk.Button(

        parent,

        text=text,

        command=command,

        font=("Helvetica",15,"bold"),

        fg="black",

        bg=color,

        activebackground=hover,

        activeforeground="black",

        relief="flat",

        bd=0,

        width=15,

        height=2,

        cursor="hand2"
    )

    return button



def predict_message():

    message = input_box.get(
        "1.0",
        tk.END
    ).strip()

    if message == "":

        messagebox.showwarning(

            "Warning",

            "Please enter a message"
        )

        return

    cleaned = rnn.text_preprocessing(
        message
    )

    vector_sentence = rnn.check_vector(
        cleaned
    )

    if len(vector_sentence) == 0:

        messagebox.showinfo(

            "No Valid Words",

            "Message contains no valid words"
        )

        return

    hidden_state = np.zeros(
        (1,rnn.rnn_nueron)
    )

    all_hidden = []

    for vector_word in vector_sentence:

        vector_word = (
            vector_word.reshape(1,-1)
        )

        z = (

            np.dot(
                vector_word,
                rnn.rnn_weights
            )

            +

            rnn.rnn_bais

            +

            np.dot(
                hidden_state,
                rnn.hidden_weights
            )
        )

        hidden_state = rnn.tanh(z)

        all_hidden.append(hidden_state)

    A = np.mean(
        all_hidden,
        axis=0
    )

    total_layers = len(rnn.weights)

    for i in range(1,total_layers):

        z = (

            np.dot(
                A,
                rnn.weights['W'+str(i)]
            )

            +

            rnn.bais['b'+str(i)]
        )

        A = rnn.relu(z)

    output = rnn.sigmoid(

        np.dot(
            A,
            rnn.weights[
                'W'+str(total_layers)
            ]
        )

        +

        rnn.bais[
            'b'+str(total_layers)
        ]
    )

    probability = output.squeeze()


    if probability >= 0.5:

        messagebox.showwarning(

            "⚠ SPAM WARNING ⚠",

            f"This message is SPAM\n\n"

            f"Probability: "

            f"{probability:.4f}"
        )

    else:

        messagebox.showinfo(

            "SAFE MESSAGE",

            f"This message is SAFE\n\n"

            f"Confidence: "

            f"{1-probability:.4f}"
        )



def train_model():

    training_window = tk.Toplevel(root)

    training_window.title(
        "Training Progress"
    )

    training_window.geometry(
        "850x500"
    )

    training_window.configure(
        bg="#0f172a"
    )

    title = tk.Label(

        training_window,

        text="Training Logs",

        font=("Helvetica",24,"bold"),

        fg="#38bdf8",

        bg="#0f172a"
    )

    title.pack(pady=15)

    log_box = ScrolledText(

        training_window,

        width=90,

        height=22,

        font=("Consolas",11),

        bg="#1e293b",

        fg="#22c55e",

        insertbackground="white"
    )

    log_box.pack(pady=10)

    log_box.insert(
        tk.END,
        "Training Started...\n\n"
    )

    def custom_print(*args):

        text = " ".join(
            str(arg) for arg in args
        )

        log_box.insert(
            tk.END,
            text + "\n"
        )

        log_box.see(tk.END)

        training_window.update()

    def run_training():

        global rnn

        import builtins

        original_print = print

        builtins.print = custom_print

        try:

            rnn = RNN(

                dataset=balanced_data,

                y_train=y_train,

                nueron=[32,16,1],

                epoch=1000,

                learning_rate=0.01
            )

            log_box.insert(

                tk.END,

                "\nTraining Completed Successfully\n"
            )

        finally:

            builtins.print = original_print

    threading.Thread(
        target=run_training
    ).start()



button_frame = tk.Frame(

    root,

    bg="#0f172a"
)

button_frame.pack(pady=20)


predict_btn = rounded_button(

    button_frame,

    "PREDICT",

    predict_message,

    "#22c55e",

    "#4ade80"
)

predict_btn.grid(
    row=0,
    column=0,
    padx=20
)


train_btn = rounded_button(

    button_frame,

    "TRAIN MODEL",

    train_model,

    "#f59e0b",

    "#fbbf24"
)

train_btn.grid(
    row=0,
    column=1,
    padx=20
)


exit_btn = rounded_button(

    root,

    "EXIT",

    root.destroy,

    "#ef4444",

    "#f87171"
)

exit_btn.pack(pady=30)



root.mainloop()
