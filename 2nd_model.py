from flask import Flask,session, g, json, Blueprint,flash, jsonify, redirect,send_file, make_response,  render_template, request, url_for, send_from_directory
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')
import numpy as np
from io import BytesIO
import plotly
import plotly.graph_objs as go
import pandas as pd
import json
import pandas as pd

N = 100
app = Flask(__name__)

app.config.from_object(__name__) # load config from this file , flaskr.py

@app.route('/')
def home():
    
    return render_template('first.html')

@app.route("/temp")
def temp():

    return render_template("index.html")


@app.route("/model", methods=[ 'POST'])
def model1():
    N = request.form['timeperiods']
    N= int(N)
    Initial_income = float(request.form["InitialIncome"])
    alpha_min = float(request.form["alpha-min"])/100
    alpha_max = float(request.form["alpha-max"])/100
    alpha = alpha_max - (alpha_max-alpha_min)*np.sin(np.linspace(1,N,N)*(2*np.pi/N)) # create a savings rate with min and max alpha
    Interest = float(request.form["Interest"])/12/100
    Initial_savings = float(request.form["Savings"])
    Initial_Consumption = float(request.form["MinConsumption"])
    Inflation_rate = float(request.form["Inflation"])/12/100
    bar, ids, df_html = create_plot(N, Initial_income, Initial_Consumption,alpha, Interest, Initial_savings,  Inflation_rate)
    
    return render_template('graph.html', ids=ids, graphJSON=bar, result=df_html)
    #return render_template("graph.html", results = figdata_png)

def create_plot(N, Initial, Initial_Consumption,alpha, Interest, Initial_savings,  Inflation_rate):
    C = np.zeros(N) # consumption
    Y = np.zeros(N) # income
    S = np.zeros(N)
    I = np.zeros(N)  #Interest on savings
    
    C[0] = Initial_Consumption
    Y[0] = Initial
    S[0] = Initial_savings + Y[0] - C[0] # total Savings
    H = np.zeros(N)  #current savings 
    H[0] = Y[0] - C[0]
    #print(alpha)
    
    time= range(0,N)
    for t in range(1, N):
        
        #S[t] = S[t-1]+ (Y[t-1]* alpha)  # Calculate total savings 
        
        C[t] = Y[t-1] + S[t-1] * (Inflation_rate) - Y[t-1]*alpha[t-1] # calculate spending adjusted on inflation & Savings
        Y[t] = C[t] +S[t-1]*Interest # calculcate income earned in this time period
        S[t] = S[t-1] +(Y[t-1]*alpha[t-1]) - (S[t-1] * Inflation_rate) # What ever is not consumed is added to savings
        I[t] = S[t-1]*Interest # Interest on savings
        H[t] = Y[t-1] - Y[t]
    #print(S)   
    dc = {"time": time, "Consumption":C, "Income":Y-I,"Savings (Y[t-1]-Y[t])":H,"Interest":I*100,"Total_Income":Y+H,  "Savings_Rate":alpha*100,"Inflation_rate":Inflation_rate,  "TotalSavings":S }
    df = pd.DataFrame(dc)
    import io
    str_io = io.StringIO()

    df.to_html(buf=str_io, classes='table table-striped', index=False)

    df_html= str_io.getvalue()
    #df.to_csv("./static/model2.csv")

    
   

    #data = [dict(Consumption,layout=dict("Consumption")), Income]
    graphs = [
            dict(data= [
                dict(x= np.array(time),
                y= C,
                type='scatter')
            ],
            layout = dict(
                title="Consumption")),
            dict(data=[
                dict(x= np.array(time),
                y= Y,
                type='scatter')
            ],
            layout = dict(
                title = "Income")),
            
            dict(data= [
                dict(x= np.array(time),
                y= S,
                type='scatter')
            ],
            layout = dict(
                title="Wealth")),
    ]
    
    ids = ["Consumtion History", "Income History", "Wealth"]
    # Convert the figures to JSON
    # PlotlyJSONEncoder appropriately converts pandas, datetime, etc
    # objects to their JSON equivalents
    graphJSON = json.dumps(graphs, cls=plotly.utils.PlotlyJSONEncoder)

    

    return graphJSON, ids, df_html


if __name__ == '__main__':
   # app.run(debug = True) 
    # app.run('127.0.0.1' , 5000 , debug=True)
    app.run('127.0.0.1' , 5002 , debug=True )