import * as tf from '@tensorflow/tfjs';
import { normalize1DArray, normalize2DArray } from './normalization.helper';
import { DynamicForecastingFunction } from '../models/dynamic-forecast-function.model';
import '@tensorflow/tfjs-backend-webgl';

// --- Type Definitions for Clarity ---
// It's assumed your normalization helpers return an object with this shape.
interface NormalizationResult1D {
  normalized: number[];
  min: number;
  max: number;
}
interface NormalizationResult2D {
  normalized: number[][];
  min: number[];
  max: number[];
}

export class FunctionPredictor {
  private model?: tf.LayersModel;

  /**
   * Trains an LSTM model on the provided time series data and forecasts the next step.
   *
   * @returns A promise that resolves to the denormalized predicted value for the next timestep.
   */
  public async forecast(
    forecastingFunction: DynamicForecastingFunction,
    updateCallback: (percentage: number) => void,
    timesteps: number = 5,
    batchSize: number = 4,
    epochs: number = 10
  ): Promise<number> {
    // CHANGED: Returns the predicted number
    await tf.setBackend('webgl');
    await tf.ready();
    console.log('Backend:', tf.getBackend());

    const targetIndex = forecastingFunction.series.findIndex((s) => s.isTarget);
    if (targetIndex === -1) {
      throw new Error(
        'A target series must be defined in the forecasting function.'
      );
    }
    const numFeatures = forecastingFunction.series.length - 1;
    const numSamples = forecastingFunction.series[0].dataPoints.length;

    // Prepare data arrays
    const allFeatures: number[][] = [];
    const targetValues: number[] = [];

    for (let i = 0; i < numSamples; i++) {
      const features: number[] = [];
      forecastingFunction.series.forEach((s, j) => {
        if (j !== targetIndex) features.push(s.dataPoints[i].value);
      });
      allFeatures.push(features);
      targetValues.push(
        forecastingFunction.series[targetIndex].dataPoints[i].value
      );
    }

    // Normalize and capture min/max for denormalization later
    const { normalized: normalizedFeatures } = normalize2DArray(
      allFeatures
    ) as NormalizationResult2D;
    const {
      normalized: normalizedTarget,
      min: targetMin,
      max: targetMax,
    } = normalize1DArray(targetValues) as NormalizationResult1D;

    // Create sliding windows for LSTM
    const { X: trainX, y: trainY } = this.createSequences(
      normalizedFeatures,
      normalizedTarget,
      timesteps
    );

    // Build LSTM model
    this.model = this.createLSTMModel([timesteps, numFeatures]);

    console.log('Training start');
    await this.trainModel(
      this.model,
      trainX,
      trainY,
      batchSize,
      epochs,
      updateCallback
    );
    console.log('Training end');
    updateCallback(-1);

    // FIXED: Manually dispose of tensors after training to prevent memory leaks
    trainX.dispose();
    trainY.dispose();

    // Use the last available sequence from the dataset to predict the next step
    const lastSequence = normalizedFeatures.slice(-timesteps);
    const normalizedPrediction = await this.predict(lastSequence);

    // FIXED: Denormalize the prediction to get the actual value
    const denormalizedPrediction =
      normalizedPrediction * (targetMax - targetMin) + targetMin;

    console.log(
      `Denormalized prediction for next step: ${denormalizedPrediction.toFixed(
        4
      )}`
    );

    return denormalizedPrediction;
  }

  /**
   * Creates sequences of data for time series forecasting.
   */
  private createSequences(
    features: number[][],
    target: number[],
    timesteps: number
  ) {
    const X: number[][][] = [];
    const y: number[] = [];

    for (let i = 0; i < features.length - timesteps; i++) {
      X.push(features.slice(i, i + timesteps));
      y.push(target[i + timesteps]);
    }

    // These tensors will be disposed of manually after training is complete
    return {
      X: tf.tensor3d(X, undefined, 'float32'),
      y: tf.tensor2d(y, [y.length, 1], 'float32'),
    };
  }

  /**
   * Defines and creates the LSTM model architecture.
   */
  private createLSTMModel(inputShape: [number, number]): tf.LayersModel {
    const model = tf.sequential();
    model.add(
      tf.layers.lstm({
        units: 100,
        inputShape: inputShape,
        returnSequences: false,
      })
    );
    model.add(tf.layers.dense({ units: 50, activation: 'relu' }));
    model.add(tf.layers.dense({ units: 25, activation: 'relu' }));
    model.add(tf.layers.dense({ units: 1 }));
    return model;
  }

  /**
   * Compiles and trains the TensorFlow.js model.
   */
  private async trainModel(
    model: tf.LayersModel,
    inputs: tf.Tensor3D,
    labels: tf.Tensor2D,
    batchSize: number,
    epochs: number,
    updateCallback: (percentage: number) => void
  ): Promise<void> {
    updateCallback(0);

    model.compile({
      optimizer: tf.train.adam(),
      loss: tf.losses.meanSquaredError,
      metrics: ['mse'],
    });

    await model.fit(inputs, labels, {
      batchSize,
      epochs,
      shuffle: true,
      callbacks: {
        onEpochEnd: (epoch, logs) => {
          console.log(`Epoch ${epoch + 1}/${epochs}:`, logs);
          updateCallback(Math.round(((epoch + 1) / epochs) * 100));
        },
      },
    });

    // Optional: Uncomment the line below to trigger a browser download of the trained model.
    // await model.save('downloads://my-lstm-model');
  }

  /**
   * Makes a prediction using the trained model for a given input sequence.
   */
  private async predict(lastSequence: number[][]): Promise<number> {
    if (!this.model) {
      throw new Error('Model has not been initialized. Call forecast() first.');
    }

    // Use tf.tidy to automatically manage and dispose of intermediate tensors
    const prediction = tf.tidy(() => {
      const inputTensor = tf.tensor3d([lastSequence]);
      const predTensor = this.model!.predict(inputTensor) as tf.Tensor;
      // Use .dataSync() to get the value synchronously within tf.tidy
      return predTensor.dataSync()[0];
    });

    return prediction;
  }
}
