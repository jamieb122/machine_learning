
import pandas as pd
from sklearn import metrics
from IPython.display import display, Markdown, HTML, Latex

def calculate_statistics(true_y, predicted_y):
    df=pd.DataFrame(index=true_y.index)
    df["Actual"]=true_y.values
    df["Predicted"]=predicted_y.values
    df["AbsoluteErr"]=abs(df["Actual"]-df["Predicted"])
    df["AbsoluteErrPct"]=df["AbsoluteErr"]/abs(df["Actual"])
    df.sort_values(by="AbsoluteErr",ascending=False,inplace=True)

    return df

def display_metrics(df):
    print(f"Mean Absolute Percentage Error: {(1/df.shape[0])*df['AbsoluteErrPct'].sum()*100} %")
    print(f"Absolute Error (Average) {df['AbsoluteErr'].mean()} yards")
    print(f"R2={metrics.r2_score(df['Actual'], df['Predicted'])}")

def display_df(df, limit_height=True):

    height="height: 450px;" if limit_height else ""

    html_table = f"""
    
    
    <div style="{height}overflow: auto; margin:0 auto">
        {df.to_html(classes="centeredtable")}
    </div>
    """
    display(HTML(html_table))
