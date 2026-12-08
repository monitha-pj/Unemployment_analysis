import seaborn as sns
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

base_dir=Path(__file__).resolve().parent

file_path=base_dir/'Unemployment in India.csv'
df=pd.read_csv(file_path)

print("Dataset loaded successfully")

print("\n------ Dataset Information ---\n")
print("Dataset shape:\n",df.shape)
print("Dataset columns:\n",df.columns)
print("Dataset information:\n")
df.info()
print("Statistical summary:\n",df.describe())


df.columns=df.columns.str.strip()
print('\n Missing values:\n',df.isnull().sum())
print("\nDuplicate rows:\n",df.duplicated().sum())
df=df.drop_duplicates()
df['Region']=df['Region'].str.strip()
df['Area']=df['Area'].str.strip()
df['Frequency']=df['Frequency'].str.strip()
df['Date'] = df['Date'].astype('string').str.strip()
df['Date'] = pd.to_datetime(df['Date'], dayfirst=True, errors='coerce')

numerical_columns=['Estimated Unemployment Rate (%)','Estimated Employed','Estimated Labour Participation Rate (%)']

for i in numerical_columns:
    df[i]=pd.to_numeric(df[i],errors='coerce')

df=df.dropna(subset=['Region','Date','Estimated Unemployment Rate (%)','Estimated Employed','Estimated Labour Participation Rate (%)','Area'])
print("Missing values after cleaning:\n",df.isnull().sum())

print("Datashape after cleaning\n",df.shape)

print('\n---Unemployment Statistics---\n')
unemployment=df['Estimated Unemployment Rate (%)']
print("Average Unemployment Rate:", unemployment.mean())
print("Maximum Unemployment Rate:", unemployment.max())
print("Minimum Unemployment Rate:", unemployment.min())
print("Standard Deviation:", unemployment.std())


print('\n---State wise unemployment---\n')
state_unemployment=df.groupby('Region')['Estimated Unemployment Rate (%)'].mean().sort_values(ascending=False)
print(state_unemployment)

print("\nTop 5 states with highest unemployment:\n")
print(state_unemployment.head(5))

print("\nTop 5 states with lowest unemployment:\n")
print(state_unemployment.tail(5))

area_unemployment=df.groupby('Area')['Estimated Unemployment Rate (%)'].mean().sort_values(ascending=False)
print("\n---Area wise unemployment(Rural VS Urban)---\n")
print(area_unemployment)

df['Covid period']=np.where(df['Date']<'2020-03-01','Pre-Covid','Post-Covid')
print("\n---Covid impact analysis---\n")
covid_analysis=df.groupby('Covid period')['Estimated Unemployment Rate (%)'].mean()
print(covid_analysis)

before=covid_analysis['Pre-Covid']
after=covid_analysis['Post-Covid']
percentage_change=((after-before)/before)*100
print("\nPercentage change in unemployment rate due to Covid-19:", percentage_change)

print("\n---state wise covid impact---\n")
state_covid=df.groupby(['Region','Covid period'])['Estimated Unemployment Rate (%)'].mean().unstack()
print(state_covid)

df['Year']=df['Date'].dt.year
df['Month']=df['Date'].dt.month
df['Month name']=df['Date'].dt.strftime('%B')

monthly_unemployment=df.groupby(df['Date'].dt.to_period('M'))['Estimated Unemployment Rate (%)'].mean()
print("\n---Monthly Unemployment Analysis---\n")
print(monthly_unemployment)

highest_month=monthly_unemployment.idxmax()
print("Month with the highest unemployment rate:",highest_month)


output_dir=base_dir/'outputs'
output_dir.mkdir(exist_ok=True)

plt.figure(figsize=(12,6))
plt.plot(monthly_unemployment.index.astype(str),monthly_unemployment.values, marker='o')
plt.xlabel('Month')
plt.ylabel('Estimated Unemployment Rate (%)')
plt.title('Monthly Unemployment Analysis')
plt.grid(True)
plt.tight_layout()
plt.savefig(output_dir/'monthly_unemployment.png')
plt.show()

plt.figure(figsize=(12,7))
state_unemployment.sort_values().plot(kind='barh',color='pink')
plt.xlabel('Estimated Unemployment Rate (%)')
plt.ylabel('States')
plt.title('State-wise Unemployment Rate')
plt.tight_layout()  
plt.savefig(output_dir/'statewise_unemployment.png')
plt.show()

plt.figure(figsize=(7,5))
area_unemployment.plot(kind='bar',color='green')
plt.xlabel('Area')
plt.ylabel('Estimated Unemployment Rate (%)')
plt.title('Area-wise Unemployment Rate')
plt.tight_layout()
plt.savefig(output_dir/'areawise_unemployment.png')
plt.show()

plt.figure(figsize=(7,5))
covid_analysis.plot(kind='bar',color='blue')
plt.xlabel('Covid Period')
plt.ylabel('Estimated Unemployment Rate (%)')
plt.title('Covid Impact on Unemployment')
plt.tight_layout()
plt.savefig(output_dir/'covid_impact.png')
plt.show()

plt.figure(figsize=(9, 6))
correlation = df.select_dtypes(include='number').corr()
sns.heatmap(
    correlation,
    annot=True,
    cmap='coolwarm',
    fmt='.2f'
)
plt.title('Correlation Between Numerical Variables')
plt.tight_layout()
plt.savefig(output_dir/'correlation_heatmap.png')
plt.show()

plt.figure(figsize=(9, 5))
plt.boxplot(
    df['Estimated Unemployment Rate (%)'].dropna()
)
plt.title('Distribution of Unemployment Rates')
plt.ylabel('Unemployment Rate (%)')
plt.tight_layout()
plt.savefig(output_dir / "unemployment_distribution.png")
plt.show()

cleaned_file=output_dir/'cleaned_unemployment_data.csv'
df.to_csv(cleaned_file, index=False)
print("\nCleaned dataset saved successfully.")