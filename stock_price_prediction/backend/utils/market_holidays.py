# ============================================
# Market Holidays for NSE/BSE
# ============================================

from datetime import datetime, timedelta

# Market holidays 2024
MARKET_HOLIDAYS_2024 = [
    {"date": "2024-01-26", "name": "Republic Day"},
    {"date": "2024-03-08", "name": "Mahashivratri"},
    {"date": "2024-03-25", "name": "Holi"},
    {"date": "2024-04-17", "name": "Ram Navami"},
    {"date": "2024-05-01", "name": "Maharashtra Day"},
    {"date": "2024-06-17", "name": "Bakri Eid"},
    {"date": "2024-07-17", "name": "Muharram"},
    {"date": "2024-08-15", "name": "Independence Day"},
    {"date": "2024-10-02", "name": "Gandhi Jayanti"},
    {"date": "2024-11-01", "name": "Diwali"},
    {"date": "2024-11-15", "name": "Gurunanak Jayanti"},
    {"date": "2024-12-25", "name": "Christmas"},
]

# Market holidays 2025
MARKET_HOLIDAYS_2025 = [
    {"date": "2025-01-26", "name": "Republic Day"},
    {"date": "2025-03-14", "name": "Holi"},
    {"date": "2025-04-10", "name": "Ram Navami"},
    {"date": "2025-05-01", "name": "Maharashtra Day"},
    {"date": "2025-08-15", "name": "Independence Day"},
    {"date": "2025-10-02", "name": "Gandhi Jayanti"},
    {"date": "2025-10-20", "name": "Diwali"},
    {"date": "2025-11-05", "name": "Gurunanak Jayanti"},
    {"date": "2025-12-25", "name": "Christmas"},
]

# Combine all holidays
ALL_HOLIDAYS = MARKET_HOLIDAYS_2024 + MARKET_HOLIDAYS_2025


def is_market_holiday(date_str):
    """
    Check if given date is a market holiday
    
    Args:
        date_str: Date string in YYYY-MM-DD format
    
    Returns:
        bool: True if holiday, False otherwise
    """
    for holiday in ALL_HOLIDAYS:
        if holiday["date"] == date_str:
            return True
    return False


def get_holiday_name(date_str):
    """
    Get holiday name for a given date
    
    Args:
        date_str: Date string in YYYY-MM-DD format
    
    Returns:
        str: Holiday name or "Market Holiday"
    """
    for holiday in ALL_HOLIDAYS:
        if holiday["date"] == date_str:
            return holiday["name"]
    return "Market Holiday"


def get_upcoming_holidays(days_ahead=30):
    """
    Get upcoming market holidays within next X days
    
    Args:
        days_ahead: Number of days to look ahead (default 30)
    
    Returns:
        list: List of upcoming holidays with date and name
    """
    today = datetime.now().date()
    upcoming = []
    
    for holiday in ALL_HOLIDAYS:
        holiday_date = datetime.strptime(holiday["date"], "%Y-%m-%d").date()
        
        if holiday_date > today:
            days_until = (holiday_date - today).days
            if days_until <= days_ahead:
                upcoming.append({
                    "date": holiday["date"],
                    "name": holiday["name"],
                    "days_until": days_until
                })
    
    return sorted(upcoming, key=lambda x: x["date"])


def is_weekend(date_str):
    """
    Check if given date is a weekend (Saturday or Sunday)
    
    Args:
        date_str: Date string in YYYY-MM-DD format
    
    Returns:
        bool: True if weekend, False otherwise
    """
    date_obj = datetime.strptime(date_str, "%Y-%m-%d")
    return date_obj.weekday() >= 5  # 5 = Saturday, 6 = Sunday


def get_trading_day_status(date_str):
    """
    Get trading status for a given date
    
    Args:
        date_str: Date string in YYYY-MM-DD format
    
    Returns:
        dict: Status information
    """
    is_holiday = is_market_holiday(date_str)
    is_weekend_day = is_weekend(date_str)
    
    if is_holiday:
        return {
            "is_trading_day": False,
            "reason": get_holiday_name(date_str),
            "status": "Holiday"
        }
    elif is_weekend_day:
        return {
            "is_trading_day": False,
            "reason": "Weekend",
            "status": "Closed"
        }
    else:
        return {
            "is_trading_day": True,
            "reason": None,
            "status": "Open"
        }


def get_next_trading_day(from_date=None):
    """
    Get the next trading day from given date
    
    Args:
        from_date: Date string in YYYY-MM-DD format (default: today)
    
    Returns:
        str: Next trading day date in YYYY-MM-DD format
    """
    if from_date is None:
        from_date = datetime.now().date()
    else:
        from_date = datetime.strptime(from_date, "%Y-%m-%d").date()
    
    next_date = from_date + timedelta(days=1)
    
    while True:
        date_str = next_date.strftime("%Y-%m-%d")
        status = get_trading_day_status(date_str)
        
        if status["is_trading_day"]:
            return date_str
        
        next_date += timedelta(days=1)


# For testing
if __name__ == "__main__":
    print("=" * 50)
    print("Market Holidays Utility")
    print("=" * 50)
    
    # Test upcoming holidays
    print("\n📅 Upcoming Holidays (next 60 days):")
    holidays = get_upcoming_holidays(60)
    for h in holidays:
        print(f"  • {h['date']}: {h['name']} (in {h['days_until']} days)")
    
    # Test today's status
    today = datetime.now().strftime("%Y-%m-%d")
    status = get_trading_day_status(today)
    print(f"\n📊 Today ({today}) Status: {status['status']}")
    if not status["is_trading_day"]:
        print(f"   Reason: {status['reason']}")
        next_day = get_next_trading_day()
        print(f"   Next trading day: {next_day}")