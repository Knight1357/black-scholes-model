# Black-Scholes Model

This project provides a small Python implementation of option pricing utilities for Black-Scholes and Black-76 models.

## Features

- Black-Scholes option pricing with spot price
- Black-76 option pricing with forward price
- Implied volatility calculation
- Common Greeks such as delta, gamma, vega, theta, and rho
- Simple notebook example in `bs_test.ipynb`

## Usage

Open `bs_test.ipynb` to see a simple call option example. The notebook solves implied volatility from a market call price, then uses that volatility to price the option with both Black-Scholes and Black-76.

The main implementation is in `src/bs.py`.
