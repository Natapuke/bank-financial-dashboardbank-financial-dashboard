# Bank Financial Performance Dashboard

## Overview
An end-to-end data analytics project analyzing financial 
performance of 16 Thai commercial banks (2020–2024), 
featuring automated ETL pipeline, interactive dashboard, 
and automated PDF report generation.

## Objectives
- Analyze profitability trends, revenue growth, and expense 
  efficiency across the Thai banking sector
- Automate financial report generation for all 16 banks
- Reduce manual reporting time from hours to under 1 minute 
  per bank

## Tools & Technologies
- **Excel**: Power Query (ETL Pipeline), VBA Macro 
  (PDF automation)
- **Google Sheets**: IMPORTRANGE, ARRAYFORMULA, Apps Script
- **Data Visualization**: Combo Chart, 100% Stacked Bar Chart
- **Functions**: SUMIFS, Pivot Table

## Dataset
- Source: DBD Data Warehouse (กรมพัฒนาธุรกิจการค้า)
- Coverage: 16 Thai commercial banks
- Period: 2020–2024 (B.E. 2563–2567)
- Metrics: Revenue, Cost of Sales, Operating Expenses, 
  Net Profit, Tax

## Workflow
Datasource (Raw Data)
↓ Power Query / IMPORTRANGE
Transform (Unpivot → Long Format)
↓ Pivot Table / Pivot Column
Financial Performance Report
↓ VBA Macro / Apps Script
PDF Reports (1 per bank, auto-generated)

## Key Results
- Built automated ETL pipeline eliminating manual 
  data preparation
- Designed Financial Performance Report with 4 key metrics:
  - Total Revenue
  - Net Profit
  - Net Profit Margin
  - Revenue Growth (YoY)
- Generated individual PDF reports for all 16 banks 
  automatically
- Pipeline auto-updates when new data is added

## Project Structure
bank-financial-dashboard/
│
├── Excel/
│ ├── DAB_Challenge_Datasource.xlsx
│ └── DAB_Challenge_Report.xlsm
│
├── Google_Sheets/
│ └── (link to Google Sheets)
│
└── README.md

## Skills Demonstrated
Data Pipeline Development, ETL, Data Transformation, 
Dashboard Design, Report Automation, Excel (Power Query, 
VBA), Google Sheets (Apps Script)
