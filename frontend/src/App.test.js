import { render, screen } from '@testing-library/react';
import App from './App';

jest.mock('react-router-dom', () => ({
  ...jest.requireActual('react-router-dom'),
  BrowserRouter: ({ children }) => <div>{children}</div>,
  Routes: ({ children }) => <div>{children}</div>,
  Route: ({ element }) => element,
}));

test('renders auth component', () => {
  render(<App />);
  const authTitle = screen.getByText(/Medical Assistant Login/i);
  expect(authTitle).toBeInTheDocument();
});
