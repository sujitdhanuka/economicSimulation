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
import random

SIMULATION_RUNS = 10000 # number of random runs averaged for each request
BATCH_SIZE = 1000 # runs calculated together (keeps memory use low)
app = Flask(__name__)

app.config.from_object(__name__) # load config from this file , flaskr.py

@app.route('/')
def home():
    
    return render_template('3rd_model.html')

@app.route("/temp")
def temp():

    return render_template("index.html")


@app.route("/model", methods=[ 'POST'])
def model1():
    
  
    # 
    """
    Initial Details
        Time Periods <input type="text" name="timeperiods" value=100><br>
        Initial Income (household) <input type="text" name = "InitialIncome" value=100><br>
        Initial Income (Firm) <input type="text" name = "InitialIncome_firm" value=100><br>
        Initial Income (Bank) <input type="text" name = "InitialIncome_bank" value=100><br>
        Initial Income (Govt) <input type="text" name = "InitialIncome_Govt" value=100><br>
        Initial Consumption(total) <input type="text" name = "Consumption" value=400> <br>
        Initial Savings <input type="text" name = "Savings" value=0> <br>
        Inflation Rate <input type="text" name = "Inflation" value=5>% YoY <br>
        Loan Interest Rate <input type= "text" name= "LoanInterestRate" value=12>% per Year<br>
        Savings Interest Rate <input type= "text" name= "SavingsInterestRate" value=8>% per Year<br>

    """
    N = int(request.form["timeperiods"])
    Initial_income = float(request.form["InitialIncome"])
    InitialIncome_firm = float(request.form["InitialIncome_firm"])
    InitialIncome_bank = float(request.form["InitialIncome_bank"])
    InitialIncome_Govt = float(request.form["InitialIncome_Govt"])
    Inflation_rate = float(request.form["Inflation"])/12/100
    LoanInterestRate = float(request.form["LoanInterestRate"])/12/100
    SavingsInterestRate = float(request.form["SavingsInterestRate"])/12/100

    #Interest = float(request.form["Interest"])/12/100 

    """
    Government Details
        Initial Infrastructure <input type = "text" name = "Initial_Infra" value = 3000><br>
        Firm Tax Rate <input type = "text" name = "Firm_TR" value = 30>% <br>
        Individual Tax Rate <input type = "text" name = "Household_TR" value = 30>%<br>
        %age of Infrastructure Exp. <input type = "text" name = "Infra" value = 30>%<br>
        %age of Rental/Income from Infrastructre <input type = "text" name = "Infra_income" value = 30>%<br>
    

    """
    Initial_Infra = float(request.form["Initial_Infra"])
    Firm_tax_rate = float(request.form["Firm_TR"])/100
    Individual_tax_rate = float(request.form["Household_TR"])/100
    Infra = float(request.form["Infra"])/100
    Infra_income = float(request.form["Infra_income"])/12/100
    
    """
    Bank Details<br>
        Initial Loan <input type = "text" name = "Initial_loan" value = 1000><br>
        Loan Term <input type="text" name="LoanTerm" value=60> months (0 = never repaid)<br>
        %age of loan for Household <input type="text" name= "Bank_household_loan" value=10>% <br>
        %age of loan from Firm <input type="text" name= "Bank_firm_loan" value=10>% <br>
        %age of loan to Government <input type="text" name= "Bank_Govt_loan" value=10>% <br>

    """
    Initial_loan = float(request.form["Initial_loan"])
    Loan_term = int(request.form["LoanTerm"]) # months
    Bank_household_loan = float(request.form["Bank_household_loan"])/100
    Bank_firm_loan = float(request.form["Bank_firm_loan"])/100
    Bank_Govt_loan = float(request.form["Bank_Govt_loan"])/100


    """
    Firm Details: 
        Assumption 100% of savings is deposited to bank and bank issues loan to firms (10X of  deposits)  <br>
        Initial Savings <input type="text" name = "FirmSavings" value=0> <br>
        profit %age (on capital invested): 0% -  <input type = "text" name = "firm_profit" value = 30>% per Year<br>
        Minimum Savings Rate <input type="text" name= "Firm-alpha-min" value=10>% <br>
        Maximum Savings Rate <input type="text" name= "Firm-alpha-max" value=10>% <br>
    """
    FirmSavings = float(request.form["FirmSavings"])
    Firm_profit_percent = float(request.form["firm_profit"])/12/100
    Firm_alpha_min = float(request.form["Firm-alpha-min"])/100
    Firm_alpha_max = float(request.form["Firm-alpha-max"])/100
    FirmAlpha = savings_rate(N, Firm_alpha_min, Firm_alpha_max)
    np.random.shuffle(FirmAlpha)
    """
    Household Details: <br></strong>
        Initial Savings <input type="text" name = "Savings" value=0> <br>
        Minimum Savings Rate <input type="text" name= "alpha-min" value=10>% <br>
        Maximum Savings Rate <input type="text" name= "alpha-max" value=10>% <br>

    """
    Initial_savings = float(request.form["Savings"])
    alpha_min = float(request.form["alpha-min"])/100
    alpha_max = float(request.form["alpha-max"])/100
    alpha = savings_rate(N, alpha_min, alpha_max)
    np.random.shuffle(alpha)
    Initial_Consumption = Initial_income
   
    Total_loanable_amount = (Initial_savings + FirmSavings)*4 +Initial_loan # M2-M4


  
    householdDetails, FirmDetails, BankDetails, GovernmentDetails, TotalDetails = average_simulations(SIMULATION_RUNS, N, alpha, FirmAlpha, Initial_Consumption, Initial_income, InitialIncome_firm, Initial_Infra, Initial_loan, Initial_savings, FirmSavings, InitialIncome_bank, InitialIncome_Govt, Infra_income, Inflation_rate, LoanInterestRate, Loan_term, SavingsInterestRate, Total_loanable_amount, Bank_household_loan, Bank_firm_loan, Bank_Govt_loan, Individual_tax_rate, Firm_tax_rate, Firm_profit_percent, Infra)

    df_household = pd.DataFrame(householdDetails)
    df_household_html = df_household.to_html()

    df_firm = pd.DataFrame(FirmDetails)
    df_Firm_html = df_firm.to_html()

    df_bank = pd.DataFrame(BankDetails)
    df_bank_html = df_bank.to_html()
    
    df_govt = pd.DataFrame(GovernmentDetails)
    df_govt_html = df_govt.to_html()

    df_total = pd.DataFrame(TotalDetails)


    bar_household, ids_household = create_plot(N, df_household)
    bar_firm, ids_firm = create_plot_firm(N, df_firm)
    bar_bank, ids_bank = create_plot_bank(N,df_bank)
    bar_govt, ids_govt = create_plot_govt(N, df_govt)
    bar_tot, ids_tot = create_plot_total(N, df_total)

    
    return render_template('3rd_graph.html', ids_household=ids_household, ids_firm=ids_firm, ids_bank=ids_bank, ids_govt=ids_govt,ids_tot=ids_tot, graphJSON_household=bar_household, graphJSON_firm=bar_firm, graphJSON_bank=bar_bank, graphJSON_govt=bar_govt, graphJSON_tot=bar_tot, result_household=df_household_html,result_firm=df_Firm_html, result_bank=df_bank_html, result_govt = df_govt_html)
    #return render_template("graph.html", results = figdata_png)

def savings_rate(N, rate_min, rate_max):
    """Savings rates for N periods, covering the full range from rate_min to rate_max"""
    return (rate_max + rate_min)/2 + (rate_max - rate_min)/2*np.cos(np.linspace(0, np.pi, N))

def average_simulations(total_runs, N, *params):
    """Run the simulation total_runs times and return the mean of every series, each run weighted equally"""
    totals = None
    remaining = total_runs
    while remaining > 0:
        runs = min(BATCH_SIZE, remaining)
        remaining -= runs
        results = simulation(N, runs, *params)
        if totals is None:
            totals = [{col: np.zeros(N) for col in details} for details in results]
        for total, details in zip(totals, results):
            for col in details:
                total[col] += details[col].sum(axis=1)
    return [{col: total[col]/total_runs for col in total} for total in totals]

def repay_loans(t, Loan_term, loans, outstanding, overdue, funds):
    """Repay month t's instalments and return the amount repaid.

    Each loan is repaid in Loan_term equal instalments, starting the month after it is issued.
    Instalments the borrower cannot cover from funds are carried over in overdue.
    """
    due = overdue[t-1]
    if Loan_term > 0:
        due = due + loans[max(t-Loan_term, 0):t].sum(axis=0)/Loan_term
    repaid = np.minimum(due, np.maximum(funds, 0))
    overdue[t] = due - repaid
    outstanding[t] = outstanding[t-1] + loans[t] - repaid
    return repaid

def simulation(N, runs, alpha, FirmAlpha,  Initial_Consumption, Initial_income, InitialIncome_firm, Initial_Infra, Initial_loan, Initial_savings, FirmSavings, InitialIncome_bank, InitialIncome_Govt, Infra_income, Inflation_rate, LoanInterestRate, Loan_term, SavingsInterestRate, Total_loanable_amount, Bank_household_loan, Bank_firm_loan, Bank_Govt_loan, Individual_tax_rate, Firm_tax_rate, Firm_profit_percent, Infra):
    """Simulate N months. Every array is (months, runs), so all the random runs are calculated together"""
    
    ##### Household ###
    C = np.zeros((N, runs)) # consumption
    Y = np.zeros((N, runs)) # income
    S = np.zeros((N, runs)) # Total Savings
    I = np.zeros((N, runs)) # Interest on Savings
    H = np.zeros((N, runs)) # Current Period Savings
    T = np.zeros((N, runs)) # Tax paid
    Household_loan = np.zeros((N, runs))
    HH_outstanding = np.zeros((N, runs)) # loan balance still owed
    HH_overdue = np.zeros((N, runs)) # instalments missed so far
    HH_repaid = np.zeros((N, runs))
    HH_available = np.zeros((N, runs)) # income left to spend or save after loan repayment
    investment_loan = np.zeros((N, runs)) # amount of loan utilised for infrastructure/ investment 80%
    Tax_collection= np.zeros((N, runs))
    HH_interest_paid = np.zeros((N, runs))
    Bank_income = np.zeros((N, runs))      # Interest Received
    Bank_expenses = np.zeros((N, runs))    # Interest Paid
    # Set inititial Values
    C[0] = Initial_Consumption
    Y[0] = Initial_income
    S[0] = Initial_savings + Y[0] - C[0] # total Savings
    H[0] = Y[0] - C[0]
    HH_available[0] = Y[0]
    
    #### Firm ######
    FC = np.zeros((N, runs)) # consumption
    FY = np.zeros((N, runs)) # income
    FS = np.zeros((N, runs)) # Total Savings
    FI = np.zeros((N, runs)) # Interest on Savings
    FH = np.zeros((N, runs)) # Current Period Savings
    FT = np.zeros((N, runs)) # Tax paid
    Firm_interest_paid = np.zeros((N, runs))
    Firm_loan = np.zeros((N, runs))
    Firm_outstanding = np.zeros((N, runs))
    Firm_overdue = np.zeros((N, runs))
    Firm_repaid = np.zeros((N, runs))
    Firm_available = np.zeros((N, runs))
    Firm_investment_loan = np.zeros((N, runs))
    FC[0] = InitialIncome_firm
    FY[0] = InitialIncome_firm
    FS[0] = FirmSavings +FY[0] - FC[0] # total Savings
    FH[0] = FY[0] - FC[0]
    Firm_available[0] = FY[0]


    # money multiplier: values from 1 to 4, in a different random order for each run
    m2 = np.random.default_rng().permuted(np.tile(np.linspace(1,4,N)[:, None], (1, runs)), axis=0)
    
    #### Bank #######
    BC = np.zeros((N, runs))
    BY = np.zeros((N, runs))
    BT = np.zeros((N, runs)) 
    Bank_income[0] = (Initial_loan*LoanInterestRate)
    Bank_expenses[0] = (S[0]+FS[0])*SavingsInterestRate
    BY[0] = InitialIncome_bank
    BC[0] = BY[0]


    GC = np.zeros((N, runs))
    GY = np.zeros((N, runs))
    G_Infrastructure = np.zeros((N, runs))
    Govt_loan = np.zeros((N, runs))
    Govt_outstanding = np.zeros((N, runs))
    Govt_overdue = np.zeros((N, runs))
    Govt_repaid = np.zeros((N, runs))
    Govt_interest_paid = np.zeros((N, runs))
    GY[0] = InitialIncome_Govt
    GC[0] = GY[0]
    G_Infrastructure[0] = Initial_Infra
    for t in range(1, N):

        ###########  CALCULATION   ###################
        """
        C = Consumption for Household
        FC = Cosumption for Firm etc
        BC = Bank Consumption
        GC = Govt. Consumption
        """
        #Consumption
        C[t] = HH_available[t-1] + S[t-1] * (Inflation_rate) - HH_available[t-1]*alpha[t-1] # calculate spending adjusted on inflation & Savings
        FC[t] = Firm_available[t-1] + FS[t-1] * (Inflation_rate) - Firm_available[t-1]*FirmAlpha[t-1] # calculate spending adjusted on inflation & Savings


        #Savings
        S[t] = S[t-1] +(HH_available[t-1]*alpha[t-1]) - (S[t-1] * Inflation_rate) # What ever is not consumed is added to savings
        FS[t] = FS[t-1] +(Firm_available[t-1]*FirmAlpha[t-1]) - (FS[t-1] * Inflation_rate) # Total savings minus inflation
        H[t] = (HH_available[t-1]*alpha[t-1]) - (S[t-1] * Inflation_rate)  # Household current savings
        FH[t] = (Firm_available[t-1]*FirmAlpha[t-1]) - (FS[t-1] * Inflation_rate) #Firm Current Savings

        #Interest
        I[t] = S[t-1]*SavingsInterestRate# Interest on savings
        FI[t] = FS[t-1]*SavingsInterestRate# Frim Interest on savings
        


        #update Total Loanable amount available with bank 
        Total_loanable_amount = Total_loanable_amount +(H[t]*m2[t])
        Total_loanable_amount = Total_loanable_amount +(FH[t]*m2[t]) # M2 - M4


        #Loan: each borrower gets a share of the pool, never more than what is left in it
        available = np.maximum(Total_loanable_amount, 0)
        Household_loan[t] = np.minimum(available*Bank_household_loan, available)
        Firm_loan[t] = np.minimum(available*Bank_firm_loan, available - Household_loan[t])
        Govt_loan[t] = np.minimum(available*Bank_Govt_loan, available - Household_loan[t] - Firm_loan[t])
        Total_loanable_amount = Total_loanable_amount - Household_loan[t] - Firm_loan[t] - Govt_loan[t] # update pool after issuing loans

        C[t] = C[t] + Household_loan[t]*.2 # the other 80% is investment, not consumption
        investment_loan[t] = investment_loan[t-1]+ (Household_loan[t]*.8)

        FC[t] = FC[t] + Firm_loan[t]*.2 # the other 80% is investment, not consumption
        Firm_investment_loan[t] = Firm_investment_loan[t-1]+ (Firm_loan[t]*.8)

        Y[t] = C[t] + Household_loan[t]*.8 + S[t-1]*SavingsInterestRate # consumption + new investment + interest: calculcate income earned in this time period
        Y[t] = Y[t] + investment_loan[t-1] * Infra_income # add income from Infrastructure
        T[t] = Y[t] * Individual_tax_rate ### Tax Calculation 
        Y[t] = Y[t] - T[t]  # Income after taxes 
        HH_interest_paid[t] = HH_outstanding[t-1]*LoanInterestRate
        
        
        #################

        Y[t] = Y[t] - HH_interest_paid[t] # Assumption Tax Benefit not allowed on interest paid
        HH_repaid[t] = repay_loans(t, Loan_term, Household_loan, HH_outstanding, HH_overdue, Y[t])
        HH_available[t] = Y[t] - HH_repaid[t]

        ########### Update Tax Collection ######
        Tax_collection[t] = Tax_collection[t]+T[t]
        #################

        ################################# Firm Calculation ###################
        FY[t] = FC[t] + Firm_loan[t]*.8 + FS[t-1]*SavingsInterestRate  # consumption + new investment + interest: calculcate income earned in this time period
        FY[t] = FY[t] + (Firm_investment_loan[t-1] * Firm_profit_percent) # add income from Capital invested
        FT[t] = FY[t] * Firm_tax_rate ### Tax Calculation 
        FY[t] = FY[t] - FT[t]  # Income after taxes 
        Firm_interest_paid[t] = Firm_outstanding[t-1]*LoanInterestRate
        

        FY[t] = FY[t] - Firm_interest_paid[t] # Assumption Tax Benefit not allowed on interest paid
        Firm_repaid[t] = repay_loans(t, Loan_term, Firm_loan, Firm_outstanding, Firm_overdue, FY[t])
        Firm_available[t] = FY[t] - Firm_repaid[t]

        ########### Update Tax Collection ######
        Tax_collection[t] = Tax_collection[t]+FT[t]



        ########## Update Bank details #######
        Govt_interest_paid[t] = Govt_outstanding[t-1]*LoanInterestRate
        # Interest received this month. The initial loan stays outstanding, so it earns interest every month
        Bank_income[t] = Initial_loan*LoanInterestRate + HH_interest_paid[t] + Firm_interest_paid[t] + Govt_interest_paid[t]
        Bank_expenses[t] = I[t] + FI[t]  # Interest paid to Household and firm this month
        BY[t] = Bank_income[t] - Bank_expenses[t]
        BT[t] = np.maximum(BY[t], 0) * Firm_tax_rate ### Tax Calculation, no tax on a loss
        BY[t] = BY[t] - BT[t]
        BC[t] = BY[t]

        Tax_collection[t] = Tax_collection[t] + BT[t]

        ############# Government Details #############
        Infra_spending = Tax_collection[t]*Infra
        G_Infrastructure[t] = G_Infrastructure[t-1] + Infra_spending + Govt_loan[t]
        GY[t] = Tax_collection[t] + G_Infrastructure[t]*Infra_income - Govt_interest_paid[t]
        Govt_repaid[t] = repay_loans(t, Loan_term, Govt_loan, Govt_outstanding, Govt_overdue, GY[t] - Infra_spending)
        GC[t] = GY[t] - Infra_spending - Govt_repaid[t] # infrastructure spending is investment, not consumption

        # Repaid money returns to the bank and can be lent again from next month
        Total_loanable_amount = Total_loanable_amount + HH_repaid[t] + Firm_repaid[t] + Govt_repaid[t]


    Bank_investment = HH_outstanding + Firm_outstanding + Govt_outstanding + Initial_loan # loans still owed to the bank
    householdDetails = {
        "HH_Consumption":C, "HH_income":Y, "HH_Tot_savings":S,"HH_loan":Household_loan, "HH_Investment":investment_loan, "HH_savings":H, "HH_interest_recd":I,"HH_Interest_paid":HH_interest_paid, "HH_taxPaid":T, "HH_loan_repaid":HH_repaid, "HH_loan_outstanding":HH_outstanding, "HH_loan_overdue":HH_overdue
    }

    FirmDetails = {
        "Firm_Consumption":FC, "Firm_income":FY, "Firm_Tot_savings":FS,"Firm_loan":Firm_loan, "Firm_Investment":Firm_investment_loan, "Firm_savings":FH, "Firm_interest_recd":FI,"Firm_Interest_paid":Firm_interest_paid, "Firm_taxPaid":FT, "Firm_loan_repaid":Firm_repaid, "Firm_loan_outstanding":Firm_outstanding, "Firm_loan_overdue":Firm_overdue
    }

    BankDetails = {
        "Bank_Consumption": BC, "Bank_Income" :BY, "Bank_Taxpaid":BT, "Interest_recd":Bank_income, "Interest_paid":Bank_expenses, "Loans_Outstanding":Bank_investment, "Loans_Repaid":HH_repaid+Firm_repaid+Govt_repaid, "Deposits":S+FS
    }

    GovernmentDetails ={
        "Govt_Consumption":GC, "Govt_Income":GY, "Govt_investment":G_Infrastructure, "Govt_loan":Govt_loan, "Govt_Interest_paid":Govt_interest_paid, "Govt_taxCollected":Tax_collection, "Govt_loan_repaid":Govt_repaid, "Govt_loan_outstanding":Govt_outstanding, "Govt_loan_overdue":Govt_overdue
    }

    TotalDetails = {
        "Total_Consumption":C+FC+BC+GC, "Total_Income":Y+FY+BY+GY, "Total_savings": S+FS, "Total_investment": investment_loan+Firm_investment_loan+G_Infrastructure
    }

    return householdDetails, FirmDetails, BankDetails, GovernmentDetails, TotalDetails
def create_plot_total(N, df):
    time = range(0,N)
    
    graphs = [
            dict(data= [
                dict(x= np.array(time),
                y= df.Total_Consumption,
                type='scatter',
                name= "Economy")
            ],
            layout = dict(
                title="Consumption")),
            dict(data=[
                dict(x= np.array(time),
                y= df.Total_Income,
                type='scatter',
                name= "Economy")
            ],
            layout = dict(
                title = "Income")),
            dict(data=[
                dict(x= np.array(time),
                y= df.Total_savings,
                type='scatter',
                name= "Economy")
            ],
            layout = dict(
                title = "Accumulated Savings")),
            dict(data=[
                dict(x= np.array(time),
                y= df.Total_investment,
                type='scatter',
                name= "Economy")
            ],
            layout = dict(
                title = "Investment"))
            
            
    ]
    
    ids = ["Consumtion History", "Income History", "Savings", "Investment"]
    # Convert the figures to JSON
    # PlotlyJSONEncoder appropriately converts pandas, datetime, etc
    # objects to their JSON equivalents
    graphJSON = json.dumps(graphs, cls=plotly.utils.PlotlyJSONEncoder)

    

    return graphJSON, ids 

def create_plot_govt(N, df):
    time = range(0,N)
    
    graphs = [
            dict(data= [
                dict(x= np.array(time),
                y= df.Govt_Consumption,
                type='scatter',
                name= "Government")
            ],
            layout = dict(
                title="Consumption")),
            dict(data=[
                dict(x= np.array(time),
                y= df.Govt_Income,
                type='scatter',
                name= "Government")
            ],
            layout = dict(
                title = "Income")),
            dict(data=[
                dict(x= np.array(time),
                y= df.Govt_investment,
                type='scatter',
                name= "Government")
            ],
            layout = dict(
                title = "Investment"))
            
            
    ]
    
    ids = ["Consumtion History", "Income History", "Investment"]
    # Convert the figures to JSON
    # PlotlyJSONEncoder appropriately converts pandas, datetime, etc
    # objects to their JSON equivalents
    graphJSON = json.dumps(graphs, cls=plotly.utils.PlotlyJSONEncoder)

    

    return graphJSON, ids 

def create_plot_bank(N, df):
    time = range(0,N)
    
    graphs = [
            dict(data= [
                dict(x= np.array(time),
                y= df.Bank_Consumption,
                type='scatter',
                name= "Bank")
            ],
            layout = dict(
                title="Consumption")),
            dict(data=[
                dict(x= np.array(time),
                y= df.Bank_Income,
                type='scatter',
                name= "Bank")
            ],
            layout = dict(
                title = "Income")),
            dict(data=[
                dict(x= np.array(time),
                y= df.Loans_Outstanding,
                type='scatter',
                name= "Bank")
            ],
            layout = dict(
                title = "Investment"))
            
            
    ]
    
    ids = ["Consumtion History", "Income History", "Investment"]
    # Convert the figures to JSON
    # PlotlyJSONEncoder appropriately converts pandas, datetime, etc
    # objects to their JSON equivalents
    graphJSON = json.dumps(graphs, cls=plotly.utils.PlotlyJSONEncoder)

    

    return graphJSON, ids  
def create_plot_firm(N, df):
    time = range(0,N)
    
    graphs = [
            dict(data= [
                dict(x= np.array(time),
                y= df.Firm_Consumption,
                type='scatter',
                name= "Firm")
            ],
            layout = dict(
                title="Consumption")),
            dict(data=[
                dict(x= np.array(time),
                y= df.Firm_income,
                type='scatter',
                name= "Firm")
            ],
            layout = dict(
                title = "Income")),
            
            dict(data= [
                dict(x= np.array(time),
                y= df.Firm_Tot_savings,
                type='scatter',
                name= "Firm")
            ],
            layout = dict(
                title="Accumulated Savings")),
            dict(data= [
                dict(x= np.array(time),
                y= df.Firm_Investment,
                type='scatter',
                name= "Firm")
            ],
            layout = dict(
                title="Investment")),
    ]
    
    ids = ["Consumtion History", "Income History", "Savings", "Investment"]
    # Convert the figures to JSON
    # PlotlyJSONEncoder appropriately converts pandas, datetime, etc
    # objects to their JSON equivalents
    graphJSON = json.dumps(graphs, cls=plotly.utils.PlotlyJSONEncoder)

    

    return graphJSON, ids  



def create_plot(N, df):
    time = range(0,N)
    #data = [dict(Consumption,layout=dict("Consumption")), Income]
    graphs = [
            dict(data= [
                dict(x= np.array(time),
                y= df.HH_Consumption,
                type='scatter',
                name= "Household")
            ],
            layout = dict(
                title="Consumption")),
            dict(data=[
                dict(x= np.array(time),
                y= df.HH_income,
                type='scatter',
                name= "Household")
            ],
            layout = dict(
                title = "Income")),
            
            dict(data= [
                dict(x= np.array(time),
                y= df.HH_Tot_savings,
                type='scatter',
                name= "Household")
            ],
            layout = dict(
                title="Accumulated Savings")),
            dict(data= [
                dict(x= np.array(time),
                y= df.HH_Investment,
                type='scatter',
                name= "Household")
            ],
            layout = dict(
                title="Investment")),
    ]
    
    ids = ["Consumtion History", "Income History", "Savings", "Investment"]
    # Convert the figures to JSON
    # PlotlyJSONEncoder appropriately converts pandas, datetime, etc
    # objects to their JSON equivalents
    graphJSON = json.dumps(graphs, cls=plotly.utils.PlotlyJSONEncoder)

    

    return graphJSON, ids


if __name__ == '__main__':
   # app.run(debug = True) 
    # app.run('127.0.0.1' , 5000 , debug=True)
    app.run('127.0.0.1' , 5003 , debug=True )