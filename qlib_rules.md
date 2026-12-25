## 1. Basic Syntax Structure
Each formula consists of the following parts:
- Variables: For example, `$close` represents the closing price, `$open` represents the opening price.
- Operators: Such as `/` (division), `-` (subtraction).
- Functions: Such as `Ref` (reference historical data), `Mean` (average), `Std` (standard deviation).

### Example:
```python
field = "Ref($close, 5)/$close"
```
Explanation:
- `Ref($close, %d)`: Reference the closing price `d` days ago.
- `/ $close`: Divide by the current closing price to calculate the relative change.

## 2. Supported Variables

Qlib supports commonly used market data variables, mainly divided into the following categories:

### Price-related Variables:
- `$close`: Closing price
- `$open`: Opening price
- `$high`: Highest price
- `$low`: Lowest price
- `$vwap`: Volume-weighted average price

### Volume-related Variables:
- `$volume`: Trading volume

## 3. Supported Functions

### Time Series Operations:
  - `Ref`: Reference historical data
  - `Max`: Rolling maximum
  - `Min`: Rolling minimum
  - `Sum`: Rolling sum
  - `Mean`: Rolling average
  - `Std`: Rolling standard deviation
  - `Var`: Rolling variance
  - `Skew`: Rolling skewness
  - `Kurt`: Rolling kurtosis
  - `Med`: Rolling median
  - `Mad`: Rolling mean absolute deviation
  - `Slope`: Rolling linear regression slope
  - `Rsquare`: Rolling regression R-squared
  - `Resi`: Rolling regression residual
  - `Rank`: Rolling percentile rank
  - `Quantile`: Rolling quantile
  - `Count`: Rolling non-null value count
  - `Delta`: Rolling difference
  - `WMA`: Rolling weighted moving average
  - `EMA`: Rolling exponential weighted average

### Element-wise Operations:
  - `Abs`: Absolute value
  - `Sign`: Sign function
  - `Log`: Logarithm
  - `Not`: Bitwise NOT
  - `Mask`: Mask specific targets

- Binary Operators:
  - Mathematical operations: `Power` (exponentiation), `Add` (addition), `Sub` (subtraction), `Mul` (multiplication), `Div` (division)
  - Comparison operations: `Greater` (maximum), `Less` (minimum), `Gt` (greater than), `Ge` (greater than or equal), `Lt` (less than), `Le` (less than or equal), `Eq` (equal), `Ne` (not equal)
  - Logical operations: `And` (bitwise AND), `Or` (bitwise OR)

- Feature Indexing:
  - `IdxMax`: Rolling maximum index
  - `IdxMin`: Rolling minimum index

### Composite Features:
- Ternary Operators:
  - `If`: Conditional operation

### Time Operations:
- Only applicable to time-indexed data:
  - `TResample`: Time resampling (e.g., aggregating data by specific frequency), parameters: 'B': Business day (excluding Saturday and Sunday), 'D': Day (daily), 'W': Week (default is weekly ending on Sunday), 'M': Month (month-end), 'SM': Semi-month (15th and month-end), 'Q': Quarter (quarter-end), 'A': Year (year-end); you can also create compound frequencies by combining time units, e.g., '2D': Every two days, '2W-MON': Every two weeks on Monday, '1Q-JAN': Every January (quarterly).

### Specific Rolling Operations:
- Binary Rolling Operators:
  - `Corr`: Rolling correlation coefficient
  - `Cov`: Rolling covariance

### PIT (Point-in-Time Operations):
  - `PIT`: Point-specific operation
  - `PRef`: Point reference operation

## 4. Writing Standards
1. Operator writing order: For combinations of multiple operators, write in the following order:
   - Parentheses: Used to control the priority of operations.
   - Element-wise operators: `Abs`, `Sign`, `Log`, `Not`, etc.
   - Binary operators: Such as `+`, `-`, `*`, `/`, `>`, `<`, `==`, etc.
   - Ternary operators: `If`.
   - Function calls: Such as `Rolling()`, `Ref()`, etc.
   
2. Use string formatting: For example, in `Ref($close, %d)`, use `%d` to format dates or other dynamically changing parts.

3. Naming conventions: Variable names usually start with `$` (e.g., `$close`), functions are usually in uppercase (e.g., `Rolling`), and operators are in lowercase (e.g., `add`).

## 5. Example Formulas:

### Rolling (Rolling Window Operation)

N = 0, retrieve the first data; N > 0, retrieve data of N periods ago; N < 0, future data, so N should not be less than 0

- `Ref`: Reference data from a specific time in the past (e.g., the closing price 5 days ago).

  ```python
  # Reference the closing price 5 days ago
  field = "Ref($close, 5)"
  ```

- `Max`: Calculate the rolling maximum.

  ```python
  # Calculate the maximum closing price of the past 10 days
  field = "Max($close, 10)"
  ```

- `Min`: Calculate the rolling minimum.

  ```python
  # Calculate the minimum closing price of the past 10 days
  field = "Min($close, 10)"
  ```

- `Sum`: Calculate the rolling sum.

  ```python
  # Calculate the sum of trading volume over the past 5 days
  field = "Sum($volume, 5)"
  ```

- `Mean`: Calculate the rolling mean.

  ```python
  # Calculate the rolling mean of the past 10 days
  field = "Mean($close, 10)"
  ```

- `Std`: Calculate the rolling standard deviation.

  ```python
  # Calculate the standard deviation of the past 10 days
  field = "Std($close, 10)"
  ```

- `Var`: Calculate the rolling variance.

  ```python
  # Calculate the variance of the past 5 days
  field = "Var($close, 5)"
  ```

- `Skew`: Calculate the rolling skewness.

  ```python
  # Calculate the rolling skewness of the past 10 days
  field = "Skew($close, 10)"
  ```

- `Kurt`: Calculate the rolling kurtosis.

  ```python
  # Calculate the rolling kurtosis of the past 5 days
  field = "Kurt($close, 5)"
  ```

- `Med`: Calculate the rolling median.

  ```python
  # Calculate the rolling median of the past 7 days
  field = "Med($close, 7)"
  ```

- `Mad`: Calculate the rolling mean absolute deviation.

  ```python
  # Calculate the rolling mean absolute deviation of the past 10 days
  field = "Mad($close, 10)"
  ```

- `Slope`: Calculate the rolling linear regression slope.

  ```python
  # Calculate the linear regression slope of the closing price over the past 30 days
  field = "Slope($close, 30)"
  ```

- `Rsquare`: Calculate the rolling regression R-squared.

  ```python
  # Calculate the regression R-squared of the past 20 days
  field = "Rsquare($close, 20)"
  ```

- `Resi`: Calculate the rolling regression residual.

  ```python
  # Calculate the regression residual of the past 20 days
  field = "Resi($close, 20)"
  ```

- `Rank`: Calculate the rolling percentile rank.

  ```python
  # Calculate the rolling rank of the past 10 days
  field = "Rank($close, 10)"
  ```

- `Quantile`: Calculate the rolling quantile.

  ```python
  # Calculate the rolling quantile of the past 5 days
  field = "Quantile($close, 5, 0.5)"  # Median
  ```

- `Count`: Calculate the rolling non-null value count.

  ```python
  # Calculate the non-null value count of the past 15 days
  field = "Count($close, 15)"
  ```

- `Delta`: Calculate the rolling difference.

  ```python
  # Calculate the difference of the past 5 days
  field = "Delta($close, 5)"
  ```

- `WMA`: Calculate the rolling weighted moving average.

  ```python
  # Calculate the weighted moving average of the past 5 days
  field = "WMA($close, 5)"
  ```

- `EMA`: Calculate the rolling exponential weighted average.

  ```python
  # Calculate the exponential weighted average of the past 5 days
  field = "EMA($close, 5)"
  ```

### Abs: Calculate the absolute value.

```python
# Calculate the absolute value of the closing price
field = "Abs($close)"
```

### Sign: Calculate the sign function.

```python
# Get the sign of the closing price
field = "Sign($close)"
```

### Log: Calculate the logarithm.

```python
# Calculate the logarithm of the closing price
field = "Log($close)"
```

### Not: Calculate the bitwise NOT.

```python
# NOT operation, for boolean values
field = "Not($close > 100)"
```

### Mask: Mask specific targets.

```python
# Mask specific targets (e.g., calculate indicators for specific stocks)
field = "Mask($close, 'AAPL')"
```

### Power: Calculate the power.

```python
# Calculate the square of the closing price
field = "Power($close, 2)"
```

### Add: Calculate addition.

```python
# Calculate the sum of the closing price and the opening price
field = "Add($close, $open)"
```

### Sub: Calculate subtraction.

```python
# Calculate the closing price minus the opening price
field = "Sub($close, $open)"
```

### Mul: Calculate multiplication.

```python
# Calculate the product of the closing price and the trading volume
field = "Mul($close, $volume)"
```

### Div: Calculate division.

```python
# Calculate the ratio of the closing price to the opening price
field = "Div($close, $open)"
```

### Greater: Calculate the maximum.

```python
# Calculate the maximum of the closing price and the opening price
field = "Greater($close, $open)"
```

### Less: Calculate the minimum.

```python
# Calculate the minimum of the closing price and the opening price
field = "Less($close, $open)"
```

### Gt: Determine the greater than relationship.

```python
# Determine if the closing price is greater than the opening price
field = "Gt($close, $open)"
```

### Ge: Determine the greater than or equal relationship.

```python
# Determine if the closing price is greater than or equal to the opening price
field = "Ge($close, $open)"
```

### Lt: Determine the less than relationship.

```python
# Determine if the closing price is less than the opening price
field = "Lt($close, $open)"
```

### Le: Determine the less than or equal relationship.

```python
# Determine if the closing price is less than or equal to the opening price
field = "Le($close, $open)"
```

### Eq: Determine the equal relationship.

```python
# Determine if the closing price is equal to the opening price
field = "Eq($close, $open)"
```

### Ne: Determine the not equal relationship.

```python
# Determine if the closing price is not equal to the opening price
field = "Ne($close, $open)"
```

### And: Bitwise AND.

```python
# Determine if the closing price is greater than 100 and the trading volume is greater than 5000
field = "And($close > 100, $volume > 5000)"
```

### Or: Bitwise OR.

```python
# Determine if the closing price is greater than 100 or the trading volume is greater than 5000
field = "Or($close > 100, $volume > 5000)"
```

### If: Conditional operator.

```python
# If the closing price is greater than the opening price, return 1; otherwise, return 0
field = "If($close > $open, 1, 0)"
```

### TResample: Time resampling (e.g., aggregating data by specific frequency).

```python
# Aggregate the closing price by week, summing
field = "TResample($close, 'W', 'sum')"
```

### Corr: Rolling correlation coefficient.

```python
# Calculate the rolling correlation coefficient between the closing price and the opening price (past 10 days)
field = "Corr($close, $open, 10)"
```

### Cov: Rolling covariance.

```python
# Calculate the rolling covariance between the closing price and the opening price (past 10 days)
field = "Cov($close, $open, 10)"
```
