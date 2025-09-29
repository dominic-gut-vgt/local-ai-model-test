import { DynamicForecastingFunction } from '../models/dynamic-forecast-function.model';

export class FunctionPredictor {
  public async forecast(
    forecastingFunction: DynamicForecastingFunction,
    updateCallback: (percentage: number) => void,
    batchSize: number = 4,
    epochs: number = 120
  ): Promise<void> {
    // Dummy function for target series
    const f: (a: number, b: number) => number = (a, b) => a * 2 + b * 5;

    // Dummy exogenous data
    const exog = Array.from({ length: 30 }, () => [
      Math.random(),
      Math.random(),
    ]);
    const exognew = Array.from({ length: 10 }, () => [
      Math.random(),
      Math.random(),
    ]);

    // Generate target series
    const ts = exog.map((x) => f(x[0], x[1]) + Math.random() / 5);

    // Load ARIMA async module correctly
    const ARIMAImport = await import('arima/async');
    const ARIMA = ARIMAImport.default;

    if (typeof ARIMA !== 'function') {
      console.log('ARIMAImport:', ARIMAImport);
      throw new Error('ARIMA is not a function. Check the module export.');
    }

    // Create and train ARIMAX model
    const arima = ARIMA({
      p: 2,
      d: 1,
      q: 2,
      verbose: false,
    }).train(ts, exog);

    // Forecast future values with exogenous series
    const [pred, errors] = arima.predict(10, exognew);    const [pred, errors] = arima.predict(10, exognew);

    console.log('Predictions:', pred);
    console.log('Forecast errors:', errors); console.log('Forecast errors:', errors);
  } }
}}

