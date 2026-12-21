import csv, os, traceback
from datetime import datetime
import gradio as gr
from pyspark.sql import SparkSession
from pyspark.ml import PipelineModel

spark = (SparkSession.builder.appName("bda_step4_8").master("local[2]")
         .config("spark.sql.session.timeZone", "UTC").getOrCreate())
spark.sparkContext.setLogLevel("ERROR")

BASE = "hdfs://localhost:9000/user/khadija/superstore/models/"
MODELS = {"Logistic regression": PipelineModel.load(BASE + "logistic_model"),
          "Random forest": PipelineModel.load(BASE + "forest_model")}

COLS = ["Ship_Mode", "Segment", "Market", "Region", "Category", "Sub_Category",
        "Order_Priority", "Sales", "Quantity", "Discount", "Shipping_Cost"]
LOG = os.path.expanduser("~/BDA_Project/app/input_log.csv")

def log(model_name, values, result):
    new = not os.path.exists(LOG)
    with open(LOG, "a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["time", "model"] + COLS + ["result"])
        w.writerow([datetime.now().isoformat(timespec="seconds"), model_name] + list(values) + [result])

def make_predict(model_name):
    def predict(ship, seg, market, region, cat, sub, prio, sales, qty, disc, ship_cost):
        vals = [ship, seg, market, region, cat, sub, prio, sales, qty, disc, ship_cost]
        try:
            if any(v is None or v == "" for v in vals):
                raise ValueError("All fields are required.")
            sales, qty, disc, ship_cost = float(sales), int(qty), float(disc), float(ship_cost)
            if sales <= 0 or qty <= 0 or ship_cost < 0:
                raise ValueError("Sales and Quantity must be above 0, Shipping cost cannot be negative.")
            if not 0 <= disc <= 1:
                raise ValueError("Discount must be between 0 and 1.")
            df = spark.createDataFrame(
                [(ship, seg, market, region, cat, sub, prio, sales, qty, disc, ship_cost)], COLS)
            row = MODELS[model_name].transform(df).select("prediction", "probability").first()
            label = "PROFIT" if row["prediction"] == 1.0 else "LOSS"
            result = f"{label} (probability of profit: {row['probability'][1]:.2f})"
            log(model_name, vals, result)
            return result
        except Exception as e:
            log(model_name, vals, "ERROR: " + str(e))
            print(traceback.format_exc())          # full traceback in the terminal
            return "Error: " + str(e)              # ONE value only
    return predict

CHOICES = {
    "Ship_Mode": ["Standard Class", "Second Class", "First Class", "Same Day"],
    "Segment": ["Consumer", "Corporate", "Home Office"],
    "Market": ["APAC", "EU", "US", "LATAM", "Africa", "EMEA", "Canada"],
    "Region": ["Oceania", "Western Europe", "Central US", "Southeast Asia", "North Asia", "Western US",
               "Eastern US", "South", "Central America", "Southern Europe", "Northern Europe",
               "Eastern Asia", "Africa"],
    "Category": ["Furniture", "Office Supplies", "Technology"],
    "Sub_Category": ["Phones", "Chairs", "Binders", "Storage", "Tables", "Accessories", "Copiers",
                     "Bookcases", "Appliances", "Machines", "Furnishings", "Paper", "Supplies",
                     "Art", "Envelopes", "Fasteners", "Labels"],
    "Order_Priority": ["Critical", "High", "Medium", "Low"],
}

def build(model_name):
    inputs = [gr.Dropdown(v, label=k, value=v[0]) for k, v in CHOICES.items()]
    inputs += [gr.Number(label="Sales", value=450), gr.Number(label="Quantity", value=3, precision=0),
               gr.Number(label="Discount (0 to 1)", value=0.1), gr.Number(label="Shipping_Cost", value=25)]
    return gr.Interface(fn=make_predict(model_name), inputs=inputs,
                        outputs=gr.Textbox(label="Prediction"), title=model_name + " - profit or loss",
                        flagging_mode="never")

app = gr.TabbedInterface([build("Logistic regression"), build("Random forest")],
                         ["Logistic regression", "Random forest"])
app.launch(server_name="127.0.0.1", server_port=7860)