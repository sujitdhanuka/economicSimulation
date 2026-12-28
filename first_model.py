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

N = 100
app = Flask(__name__)

app.config.from_object(__name__) # load config from this file , flaskr.py

@app.route('/')
def home():
    
    return render_template('first.html')

@app.route("/model", methods=[ 'POST'])
def model1():
    N = int(request.form['timeperiods'])
    Initial_income = float(request.form["InitialIncome"])
 
    Initial_Consumption = float(request.form["MinConsumption"])

    
    
    
    N= int(N)
    
    bar, ids= create_plot(N, Initial_income, Initial_Consumption)
    
    return render_template('graph.html', ids=ids, graphJSON=bar)
    #return render_template("graph.html", results = figdata_png)

def create_plot(N, Initial_income, Initial_Consumption):
    C = np.zeros(N) # consumption
    Y = np.zeros(N) # income
   
    C[0] = Initial_Consumption
    Y[0] = Initial_income
  
  
    for t in range(1, N):
        C[t] = Y[t-1] # calculate spending based on earlier income
        Y[t] = C[t]   # calculcate income earned in this time period
   


    graphs = [
            dict(data= [
                dict(x= np.linspace(0, N, N),
                y= C,
                type='scatter')
            ],
            layout = dict(
                title="Consumption")),
            dict(data=[
                dict(x= np.linspace(0, N, N),
                y= Y,
                type='scatter')
            ],
            layout = dict(
                title = "Income"))

    ]
    #ids = ['graph-{}'.format(i+1) for i, _ in enumerate(graphs)]
    ids = ["Consumtion History", "Income History"]
    # Convert the figures to JSON
    # PlotlyJSONEncoder appropriately converts pandas, datetime, etc
    # objects to their JSON equivalents
    graphJSON = json.dumps(graphs, cls=plotly.utils.PlotlyJSONEncoder)

    

    return graphJSON, ids

if __name__ == '__main__':
   # app.run(debug = True) 
    # app.run('127.0.0.1' , 5000 , debug=True)
    app.run('127.0.0.1' , 5001 , debug=True )
