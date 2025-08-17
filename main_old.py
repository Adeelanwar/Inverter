import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime, timedelta
import matplotlib.dates as mdates
from matplotlib.widgets import SpanSelector
import warnings
warnings.filterwarnings('ignore')

def load_and_clean_data(file_path):
    """Load and clean the solar system data from CSV or XLSX"""
    if file_path.lower().endswith('.csv'):
        df = pd.read_csv(file_path)
    elif file_path.lower().endswith(('.xlsx', '.xls')):
        df = pd.read_excel(file_path)
    else:
        raise ValueError("Unsupported file format. Please use CSV or XLSX.")
    df['Time'] = pd.to_datetime(df['Time'])
    
    # Essential columns including grid data
    essential_columns = [
        'Time', 'Photovoltaic power (kW)', 'Output active power (kW)',
        'AC Input Voltage (V)', 'Mains charging current (A)',
        'Photovoltaic voltage (V)', 'Battery capacity (%)', 'Battery voltage (V)'
    ]
    
    # Keep only available columns
    available_cols = [col for col in essential_columns if col in df.columns]
    df = df[available_cols].copy()
    
    # Convert to numeric
    numeric_cols = [col for col in df.columns if col != 'Time']
    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors='coerce')
    
    df = df.sort_values('Time').reset_index(drop=True)
    return df

def fill_missing_data(df, interval_minutes=5):
    """Fill missing time intervals and interpolate"""
    print(f"Original data points: {len(df)}")
    
    # Create complete time range
    start_time = df['Time'].min().replace(second=0, microsecond=0)
    start_time = start_time.replace(minute=(start_time.minute // interval_minutes) * interval_minutes)
    end_time = df['Time'].max()
    
    complete_time_range = pd.date_range(start=start_time, end=end_time, freq=f'{interval_minutes}min')
    complete_df = pd.DataFrame({'Time': complete_time_range})
    
    # Merge and interpolate
    df_complete = pd.merge(complete_df, df, on='Time', how='left')
    
    # Interpolate missing values
    for col in df_complete.columns:
        if col != 'Time':
            df_complete[col] = df_complete[col].interpolate(method='linear')
            df_complete[col] = df_complete[col].fillna(method='ffill').fillna(method='bfill')
    
    # Set nighttime solar values to 0
    if 'Photovoltaic voltage (V)' in df_complete.columns:
        night_mask = df_complete['Photovoltaic voltage (V)'] < 50
        df_complete.loc[night_mask, 'Photovoltaic power (kW)'] = 0
    
    print(f"Complete data points: {len(df_complete)}")
    return df_complete

def calculate_power_and_energy(df, interval_minutes=5):
    """Calculate power and energy values including grid"""
    time_interval_hours = interval_minutes / 60
    
    # Calculate grid power (AC Input Voltage * Mains charging current / 1000)
    df['Grid power (kW)'] = 0  # Default to 0
    if 'AC Input Voltage (V)' in df.columns and 'Mains charging current (A)' in df.columns:
        mask = df['AC Input Voltage (V)'] > 50
        df.loc[mask, 'Grid power (kW)'] = (df.loc[mask, 'Battery voltage (V)'] * df.loc[mask, 'Mains charging current (A)']) / 1000
    
    # Ensure we have the required columns, fill with 0 if missing
    if 'Photovoltaic power (kW)' not in df.columns:
        df['Photovoltaic power (kW)'] = 0
    if 'Output active power (kW)' not in df.columns:
        df['Output active power (kW)'] = 0
    
    # Calculate energy for each interval
    df['pv_energy_kwh'] = df['Photovoltaic power (kW)'] * time_interval_hours
    df['output_energy_kwh'] = df['Output active power (kW)'] * time_interval_hours
    df['grid_energy_kwh'] = df['Grid power (kW)'] * time_interval_hours
    
    # Calculate cumulative totals
    df['cumulative_pv_kwh'] = df['pv_energy_kwh'].cumsum()
    df['cumulative_output_kwh'] = df['output_energy_kwh'].cumsum()
    df['cumulative_grid_kwh'] = df['grid_energy_kwh'].cumsum()
    
    # Add time features
    df['date'] = df['Time'].dt.date
    df['hour'] = df['Time'].dt.hour
    
    return df

def filter_data_by_time_range(df, start_time=None, end_time=None):
    """Filter data by time range"""
    if start_time is None and end_time is None:
        return df
    
    df_filtered = df.copy()
    
    if start_time is not None:
        if isinstance(start_time, str):
            start_time = pd.to_datetime(start_time)
        df_filtered = df_filtered[df_filtered['Time'] >= start_time]
    
    if end_time is not None:
        if isinstance(end_time, str):
            end_time = pd.to_datetime(end_time)
        df_filtered = df_filtered[df_filtered['Time'] <= end_time]
    
    print(f"Filtered data: {len(df_filtered)} points from {df_filtered['Time'].min()} to {df_filtered['Time'].max()}")
    return df_filtered.reset_index(drop=True)

def get_time_range_from_user():
    """Interactive function to get time range from user"""
    print("\n" + "="*60)
    print("📅 TIME RANGE SELECTION")
    print("="*60)
    print("Options:")
    print("1. Analyze full dataset")
    print("2. Select specific time range")
    print("3. Select recent N hours")
    print("4. Select specific date")
    
    choice = input("\nEnter your choice (1-4): ").strip()
    
    start_time = None
    end_time = None
    
    if choice == '2':
        print("\nEnter time range (format: YYYY-MM-DD HH:MM:SS or YYYY-MM-DD)")
        start_input = input("Start time: ").strip()
        end_input = input("End time: ").strip()
        
        try:
            start_time = pd.to_datetime(start_input)
            end_time = pd.to_datetime(end_input)
        except:
            print("⚠️ Invalid time format. Using full dataset.")
            
    elif choice == '3':
        try:
            hours = float(input("Enter number of hours from the end: "))
            end_time = None  # Will be set to max time in dataset
            # start_time will be calculated after we know the max time
            return 'recent', hours
        except:
            print("⚠️ Invalid number. Using full dataset.")
            
    elif choice == '4':
        date_input = input("Enter date (YYYY-MM-DD): ").strip()
        try:
            date = pd.to_datetime(date_input).date()
            start_time = pd.to_datetime(f"{date} 00:00:00")
            end_time = pd.to_datetime(f"{date} 23:59:59")
        except:
            print("⚠️ Invalid date format. Using full dataset.")
    
    return start_time, end_time

def create_power_curves_visualization(df, title_suffix=""):
    """Create beautiful power curves visualization"""
    
    # Set style
    plt.style.use('default')
    
    # Color scheme
    pv_color = '#FF8C00'        # Dark Orange for PV
    output_color = '#1E90FF'    # Dodger Blue for Output
    grid_color = '#32CD32'      # Lime Green for Grid
    
    # Create figure with subplots
    fig, axes = plt.subplots(3, 2, figsize=(18, 16))
    fig.suptitle(f'Solar Power System Analysis{title_suffix}', fontsize=18, fontweight='bold')
    
    # 1. Main Power Curves
    ax1 = axes[0, 0]
    ax1.plot(df['Time'], df['Photovoltaic power (kW)'], 
             color=pv_color, linewidth=2.5, label='PV Generation', alpha=0.9)
    ax1.plot(df['Time'], df['Output active power (kW)'], 
             color=output_color, linewidth=2.5, label='Output Power', alpha=0.9)
    ax1.plot(df['Time'], df['Grid power (kW)'], 
             color=grid_color, linewidth=2.5, label='Grid Power', alpha=0.9)
    
    ax1.fill_between(df['Time'], df['Photovoltaic power (kW)'], alpha=0.2, color=pv_color)
    ax1.fill_between(df['Time'], df['Output active power (kW)'], alpha=0.2, color=output_color)
    ax1.fill_between(df['Time'], df['Grid power (kW)'], alpha=0.2, color=grid_color)
    
    ax1.set_title('Power Curves: PV Generation, Output & Grid', fontsize=14, fontweight='bold')
    ax1.set_ylabel('Power (kW)', fontweight='bold')
    ax1.legend(loc='upper right')
    ax1.grid(True, alpha=0.3)
    ax1.tick_params(axis='x', rotation=45)
    
    # 2. Cumulative Energy
    ax2 = axes[0, 1]
    ax2.plot(df['Time'], df['cumulative_pv_kwh'], 
             color=pv_color, linewidth=3, label=f'PV Total: {df["cumulative_pv_kwh"].iloc[-1]:.2f} kWh')
    ax2.plot(df['Time'], df['cumulative_output_kwh'], 
             color=output_color, linewidth=3, label=f'Output Total: {df["cumulative_output_kwh"].iloc[-1]:.2f} kWh')
    ax2.plot(df['Time'], df['cumulative_grid_kwh'], 
             color=grid_color, linewidth=3, label=f'Grid Total: {df["cumulative_grid_kwh"].iloc[-1]:.2f} kWh')
    
    ax2.set_title('Cumulative Energy Totals', fontsize=14, fontweight='bold')
    ax2.set_ylabel('Cumulative Energy (kWh)', fontweight='bold')
    ax2.legend(loc='upper left')
    ax2.grid(True, alpha=0.3)
    ax2.tick_params(axis='x', rotation=45)
    
    # 3. Stacked Area Chart
    ax3 = axes[1, 0]
    ax3.stackplot(df['Time'], 
                  df['Photovoltaic power (kW)'], 
                  df['Grid power (kW)'],
                  labels=['PV Generation', 'Grid Power'],
                  colors=[pv_color, grid_color], alpha=0.7)
    ax3.plot(df['Time'], df['Output active power (kW)'], 
             color=output_color, linewidth=3, label='Output Demand', alpha=0.9)
    
    ax3.set_title('Energy Sources vs Demand', fontsize=14, fontweight='bold')
    ax3.set_ylabel('Power (kW)', fontweight='bold')
    ax3.legend(loc='upper right')
    ax3.grid(True, alpha=0.3)
    ax3.tick_params(axis='x', rotation=45)
    
    # 4. Power Balance
    df['net_generation'] = df['Photovoltaic power (kW)'] + df['Grid power (kW)']
    df['power_balance'] = df['net_generation'] - df['Output active power (kW)']
    
    ax4 = axes[1, 1]
    colors = ['green' if x >= 0 else 'red' for x in df['power_balance']]
    ax4.bar(range(len(df)), df['power_balance'], color=colors, alpha=0.6, width=1)
    
    # Set x-axis to show time labels for every nth point
    n_labels = min(10, len(df))
    step = max(1, len(df) // n_labels)
    x_positions = range(0, len(df), step)
    x_labels = [df.iloc[i]['Time'].strftime('%m-%d\n%H:%M') for i in x_positions]
    ax4.set_xticks(x_positions)
    ax4.set_xticklabels(x_labels, rotation=45)
    
    ax4.axhline(y=0, color='black', linestyle='-', alpha=0.5)
    ax4.set_title('Power Balance (Generation - Consumption)', fontsize=14, fontweight='bold')
    ax4.set_ylabel('Power Balance (kW)', fontweight='bold')
    ax4.grid(True, alpha=0.3)
    
    # 5. Daily Energy Totals
    if len(df) > 0:
        daily_totals = df.groupby('date').agg({
            'pv_energy_kwh': 'sum',
            'output_energy_kwh': 'sum',
            'grid_energy_kwh': 'sum'
        }).round(3)
        
        if len(daily_totals) > 0:
            ax5 = axes[2, 0]
            width = 0.25
            x = range(len(daily_totals))
            
            bars1 = ax5.bar([i - width for i in x], daily_totals['pv_energy_kwh'], 
                           width, label='PV Energy', color=pv_color, alpha=0.8)
            bars2 = ax5.bar(x, daily_totals['output_energy_kwh'], 
                           width, label='Output Energy', color=output_color, alpha=0.8)
            bars3 = ax5.bar([i + width for i in x], daily_totals['grid_energy_kwh'], 
                           width, label='Grid Energy', color=grid_color, alpha=0.8)
            
            # Add value labels
            for bars in [bars1, bars2, bars3]:
                for bar in bars:
                    height = bar.get_height()
                    if height > 0.01:  # Only label if significant
                        ax5.text(bar.get_x() + bar.get_width()/2., height,
                                f'{height:.2f}', ha='center', va='bottom', fontsize=8)
            
            ax5.set_title('Daily Energy Summary', fontsize=14, fontweight='bold')
            ax5.set_ylabel('Energy (kWh)', fontweight='bold')
            ax5.set_xlabel('Date', fontweight='bold')
            ax5.set_xticks(x)
            ax5.set_xticklabels([str(date) for date in daily_totals.index], rotation=45)
            ax5.legend()
            ax5.grid(True, alpha=0.3, axis='y')
    
    # 6. Summary Statistics
    ax6 = axes[2, 1]
    ax6.axis('off')
    
    # Calculate statistics
    total_pv = df['pv_energy_kwh'].sum()
    total_output = df['output_energy_kwh'].sum()
    total_grid = df['grid_energy_kwh'].sum()
    
    peak_pv = df['Photovoltaic power (kW)'].max()
    peak_output = df['Output active power (kW)'].max()
    peak_grid = df['Grid power (kW)'].max()
    
    avg_pv = df['Photovoltaic power (kW)'].mean()
    avg_output = df['Output active power (kW)'].mean()
    avg_grid = df['Grid power (kW)'].mean()
    
    duration = (df['Time'].max() - df['Time'].min()).total_seconds() / 3600
    
    summary_text = f"""
📊 POWER SYSTEM SUMMARY

⏱️ Period: {duration:.1f} hours
📅 From: {df['Time'].min().strftime('%Y-%m-%d %H:%M')}
📅 To: {df['Time'].max().strftime('%Y-%m-%d %H:%M')}

⚡ ENERGY TOTALS:
🌞 PV Generated: {total_pv:.3f} kWh
🔌 Output Used: {total_output:.3f} kWh  
🏠 Grid Used: {total_grid:.3f} kWh

🔥 PEAK POWER:
🌞 Max PV: {peak_pv:.3f} kW
🔌 Max Output: {peak_output:.3f} kW
🏠 Max Grid: {peak_grid:.3f} kW

📈 AVERAGE POWER:
🌞 Avg PV: {avg_pv:.3f} kW
🔌 Avg Output: {avg_output:.3f} kW
🏠 Avg Grid: {avg_grid:.3f} kW

💡 INSIGHTS:
"""
    
    # Add insights
    total_generation = total_pv + total_grid
    if total_generation > 0:
        pv_percentage = (total_pv / total_generation) * 100
        summary_text += f"🌞 Solar contribution: {pv_percentage:.1f}%\n"
    
    if total_output > 0:
        if total_pv >= total_output:
            surplus = total_pv - total_output
            summary_text += f"✅ PV surplus: {surplus:.3f} kWh\n"
        else:
            deficit = total_output - total_pv
            summary_text += f"⚠️ PV deficit: {deficit:.3f} kWh\n"
            
        pv_coverage = (total_pv / total_output) * 100
        summary_text += f"🎯 PV covers {pv_coverage:.1f}% of demand"
    
    ax6.text(0.05, 0.95, summary_text, transform=ax6.transAxes, fontsize=10,
             verticalalignment='top', bbox=dict(boxstyle="round,pad=0.4", 
             facecolor="lightblue", alpha=0.8))
    
    plt.tight_layout()
    return fig, df

def print_detailed_summary(df):
    """Print detailed summary to console"""
    
    print("\n" + "="*70)
    print("🔋 DETAILED SOLAR POWER SYSTEM ANALYSIS")
    print("="*70)
    
    # Time period
    duration_hours = (df['Time'].max() - df['Time'].min()).total_seconds() / 3600
    print(f"\n📅 ANALYSIS PERIOD:")
    print(f"   Start: {df['Time'].min().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"   End:   {df['Time'].max().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"   Duration: {duration_hours:.2f} hours ({duration_hours/24:.1f} days)")
    
    # Energy totals
    total_pv = df['pv_energy_kwh'].sum()
    total_output = df['output_energy_kwh'].sum()
    total_grid = df['grid_energy_kwh'].sum()
    
    print(f"\n⚡ ENERGY SUMMARY:")
    print(f"   🌞 Total PV Generated:     {total_pv:.4f} kWh")
    print(f"   🔌 Total Output Consumed:  {total_output:.4f} kWh")
    print(f"   🏠 Total Grid Used:        {total_grid:.4f} kWh")
    print(f"   📊 Total Input Energy:     {(total_pv + total_grid):.4f} kWh")
    
    # Power statistics
    print(f"\n🔥 POWER STATISTICS:")
    print(f"   Peak PV Generation:      {df['Photovoltaic power (kW)'].max():.4f} kW")
    print(f"   Peak Output Consumption: {df['Output active power (kW)'].max():.4f} kW")
    print(f"   Peak Grid Usage:         {df['Grid power (kW)'].max():.4f} kW")
    print(f"   Average PV Generation:   {df['Photovoltaic power (kW)'].mean():.4f} kW")
    print(f"   Average Consumption:     {df['Output active power (kW)'].mean():.4f} kW")
    print(f"   Average Grid Usage:      {df['Grid power (kW)'].mean():.4f} kW")
    
    # Efficiency and balance
    total_input = total_pv + total_grid
    if total_input > 0:
        efficiency = (total_output / total_input) * 100
        print(f"\n📈 SYSTEM PERFORMANCE:")
        print(f"   System Efficiency:       {efficiency:.2f}%")
        print(f"   Solar Contribution:      {(total_pv/total_input*100):.2f}%")
        print(f"   Grid Contribution:       {(total_grid/total_input*100):.2f}%")
    
    # Energy balance
    balance = total_pv - total_output
    print(f"\n⚖️  ENERGY BALANCE:")
    if balance > 0:
        print(f"   ✅ PV Energy Surplus:      {balance:.4f} kWh")
        print(f"   🎯 Self-Sufficiency:       {(total_pv/total_output*100):.2f}%")
    else:
        print(f"   ⚠️  Energy Deficit:         {abs(balance):.4f} kWh")
        print(f"   🔋 PV Coverage:            {(total_pv/total_output*100):.2f}%")
    
    # Daily averages if more than 1 day
    if duration_hours > 24:
        days = duration_hours / 24
        print(f"\n📊 DAILY AVERAGES:")
        print(f"   Average Daily PV:        {total_pv/days:.4f} kWh/day")
        print(f"   Average Daily Consumption: {total_output/days:.4f} kWh/day")
        print(f"   Average Daily Grid Use:  {total_grid/days:.4f} kWh/day")

def main(csv_file='report_3.xlsx'):
    """Enhanced main function with time range selection"""
    
    print("🔄 Solar Power System Analysis with Time Range Selection")
    print("="*60)
    
    
    try:
        # Load and process data
        print("\n📂 Loading data...")
        df_raw = load_and_clean_data(csv_file)
        df_processed = calculate_power_and_energy(df_raw)
        
        print(f"\n📊 Dataset Summary:")
        print(f"   Total data points: {len(df_processed)}")
        print(f"   Time range: {df_processed['Time'].min()} to {df_processed['Time'].max()}")
        print(f"   Duration: {(df_processed['Time'].max() - df_processed['Time'].min()).total_seconds()/3600:.1f} hours")
        
        # Get time range selection from user
        time_selection = get_time_range_from_user()
        
        if time_selection == ('recent', None):
            # Use full dataset
            df_filtered = df_processed
            title_suffix = " - Full Dataset"
        elif isinstance(time_selection, tuple) and len(time_selection) == 2 and time_selection[0] == 'recent':
            # Recent N hours
            hours = time_selection[1]
            end_time = df_processed['Time'].max()
            start_time = end_time - timedelta(hours=hours)
            df_filtered = filter_data_by_time_range(df_processed, start_time, end_time)
            title_suffix = f" - Last {hours} Hours"
        else:
            # Specific time range
            start_time, end_time = time_selection
            df_filtered = filter_data_by_time_range(df_processed, start_time, end_time)
            if start_time and end_time:
                title_suffix = f" - {start_time.strftime('%m-%d %H:%M')} to {end_time.strftime('%m-%d %H:%M')}"
            elif start_time:
                title_suffix = f" - From {start_time.strftime('%m-%d %H:%M')}"
            elif end_time:
                title_suffix = f" - Until {end_time.strftime('%m-%d %H:%M')}"
            else:
                title_suffix = " - Full Dataset"
        
        if len(df_filtered) == 0:
            print("❌ No data found in the selected time range!")
            return
        
        # Recalculate cumulative values for filtered data
        df_filtered = calculate_power_and_energy(df_filtered)
        
        # Print detailed summary
        print_detailed_summary(df_filtered)
        
        # Create visualizations
        print(f"\n🎨 Creating visualizations for {len(df_filtered)} data points...")
        fig, df_final = create_power_curves_visualization(df_filtered, title_suffix)
        
        # Show plot
        plt.show()
        
        # Save results
        print("\n💾 Saving filtered results...")
        
        # Save the filtered and processed data
        output_cols = ['Time', 'Photovoltaic power (kW)', 'Output active power (kW)', 'Grid power (kW)',
                      'pv_energy_kwh', 'output_energy_kwh', 'grid_energy_kwh',
                      'cumulative_pv_kwh', 'cumulative_output_kwh', 'cumulative_grid_kwh']
        
        available_output_cols = [col for col in output_cols if col in df_final.columns]
        df_final[available_output_cols].to_csv('filtered_solar_analysis.csv', index=False)
        
        print("✅ Analysis complete!")
        print("📁 File saved: filtered_solar_analysis.csv")
        
        # Ask if user wants to analyze another time range
        while True:
            another = input("\n❓ Analyze another time range? (y/n): ").strip().lower()
            if another in ['y', 'yes']:
                # Recursive call for another analysis
                time_selection = get_time_range_from_user()
                if time_selection != (None, None):
                    if isinstance(time_selection, tuple) and time_selection[0] == 'recent':
                        hours = time_selection[1]
                        end_time = df_processed['Time'].max()
                        start_time = end_time - timedelta(hours=hours)
                        df_new = filter_data_by_time_range(df_processed, start_time, end_time)
                        title_suffix = f" - Last {hours} Hours"
                    else:
                        start_time, end_time = time_selection
                        df_new = filter_data_by_time_range(df_processed, start_time, end_time)
                        if start_time and end_time:
                            title_suffix = f" - {start_time.strftime('%m-%d %H:%M')} to {end_time.strftime('%m-%d %H:%M')}"
                        else:
                            title_suffix = " - Custom Range"
                    
                    if len(df_new) > 0:
                        df_new = calculate_power_and_energy(df_new)
                        print_detailed_summary(df_new)
                        fig, _ = create_power_curves_visualization(df_new, title_suffix)
                        plt.show()
                    else:
                        print("❌ No data found in the selected time range!")
            elif another in ['n', 'no']:
                break
            else:
                print("Please enter 'y' or 'n'")
        
    except FileNotFoundError:
        print(f"❌ Error: Could not find file '{csv_file}'")
        print("Please update the csv_file path in the main() function.")
        
        # For demo purposes, create sample data
        print("\n📝 Creating sample data for demonstration...")
        create_sample_data()
        
    except Exception as e:
        print(f"❌ Error: {str(e)}")
        import traceback
        traceback.print_exc()

def create_sample_data():
    """Create sample data for demonstration"""
    
    # Generate sample data
    dates = pd.date_range(start='2025-08-14 00:00:00', end='2025-08-15 23:55:00', freq='5min')
    
    sample_data = []
    for i, dt in enumerate(dates):
        hour = dt.hour
        
        # Solar generation pattern (0 at night, peak at noon)
        if 6 <= hour <= 18:
            pv_power = max(0, 2 * np.sin((hour - 6) * np.pi / 12) + 0.2 * np.random.normal())
        else:
            pv_power = 0
        # Load pattern (varying throughout day)
        base_load = 0.3
        if 6 <= hour <= 22:
            output_power = base_load + 0.3 + 0.2 * np.sin((hour - 6) * np.pi / 8) + 0.1 * np.random.normal()
        else:
            output_power = base_load + 0.1 * np.random.normal()
        
        # Grid power (supplement when PV is insufficient)
        grid_power = max(0, output_power - pv_power + 0.05 * np.random.normal())
        
        # Ensure positive values
        pv_power = max(0, pv_power)
        output_power = max(0, output_power)
        grid_power = max(0, grid_power)
        
        sample_data.append({
            'Time': dt,
            'Photovoltaic power (kW)': pv_power,
            'Output active power (kW)': output_power,
            'AC Input Voltage (V)': 230 if grid_power > 0 else 0,
            'Mains charging current (A)': grid_power * 1000 / 230 if grid_power > 0 else 0,
            'Photovoltaic voltage (V)': 220 if pv_power > 0 else 12,
            'Battery capacity (%)': 50 + 30 * np.sin(i * 0.01)
        })
    
    df_sample = pd.DataFrame(sample_data)
    df_sample.to_csv('sample_solar_data.csv', index=False)
    print("✅ Sample data created: sample_solar_data.csv")
    print("🔄 Please run the script again with this sample data!")

if __name__ == "__main__":
    main('Data\\Device_DailyReport_Solar Home_2025-08-16-2025-08-16_sw.xlsx')