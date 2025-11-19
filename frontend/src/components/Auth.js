import React, { useState, useContext } from 'react';
import { useNavigate } from 'react-router-dom';
import { AuthContext } from '../context/AuthContext';
import { supabase } from '../supabaseClient';
import './Auth.css';

const Auth = () => {
    const [isLoginMode, setIsLoginMode] = useState(true);
    const [email, setEmail] = useState('');
    const [password, setPassword] = useState('');
    const [name, setName] = useState('');
    const [age, setAge] = useState('');
    const [gender, setGender] = useState('');
    const [weight, setWeight] = useState('');
    const [height, setHeight] = useState('');
    const [conditions, setConditions] = useState('');
    const [diabetes, setDiabetes] = useState(false);
    const [hypertension, setHypertension] = useState(false);
    const [error, setError] = useState('');
    const [loading, setLoading] = useState(false);

    const { login } = useContext(AuthContext);
    const navigate = useNavigate();

    const toggleMode = (e) => {
        e.preventDefault();
        setIsLoginMode(prevMode => !prevMode);
    };

    const handleLogin = async () => {
        setLoading(true);
        setError('');
        const { data, error } = await supabase.auth.signInWithPassword({ email, password });
        if (error) {
            setError(error.message);
        } else if (data.user) {
            login(data.user);
            navigate('/chat');
        }
        setLoading(false);
    };

    const handleSignup = async () => {
        setLoading(true);
        setError('');
        try {
            const response = await fetch('http://127.0.0.1:5000/signup', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({
                    email,
                    password,
                    name,
                    age: parseInt(age) || null,
                    gender: gender || null,
                    weight: parseFloat(weight) || null,
                    height: parseFloat(height) || null,
                    diabetes,
                    hypertension,
                    conditions: conditions.split(',').map(s => s.trim()).filter(s => s)
                })
            });
            const result = await response.json();
            if (!response.ok) {
                throw new Error(result.detail || 'Signup failed.');
            }
            alert(result.message);
            setIsLoginMode(true);
        } catch (error) {
            setError(error.message);
        }
        setLoading(false);
    };

    const handleSubmit = async (e) => {
        e.preventDefault();
        if (isLoginMode) {
            await handleLogin();
        } else {
            await handleSignup();
        }
    };

    return (
        <div id="auth-container">
            <h2 id="auth-title">{isLoginMode ? 'Medical Assistant Login' : 'Create an Account'}</h2>
            {error && <p style={{ color: 'red' }}>{error}</p>}
            <form id="auth-form" className="auth-form" onSubmit={handleSubmit}>
                <input type="email" placeholder="Email" required value={email} onChange={(e) => setEmail(e.target.value)} />
                <input type="password" placeholder="Password" required value={password} onChange={(e) => setPassword(e.target.value)} />

                {!isLoginMode && (
                    <div id="medical-fields">
                        <input type="text" placeholder="Full Name" value={name} onChange={(e) => setName(e.target.value)} />
                        <div className="split-row">
                            <input type="number" placeholder="Age" value={age} onChange={(e) => setAge(e.target.value)} />
                            <input type="text" placeholder="Gender" value={gender} onChange={(e) => setGender(e.target.value)} />
                        </div>
                        <div className="split-row">
                            <input type="number" placeholder="Weight (kg)" value={weight} onChange={(e) => setWeight(e.target.value)} />
                            <input type="number" placeholder="Height (cm)" value={height} onChange={(e) => setHeight(e.target.value)} />
                        </div>
                        <input type="text" placeholder="Current symptoms (comma-separated)" value={conditions} onChange={(e) => setConditions(e.target.value)} />
                        <div className="checkbox-group">
                            <label><input type="checkbox" checked={diabetes} onChange={(e) => setDiabetes(e.target.checked)} /> Diabetes</label>
                            <label><input type="checkbox" checked={hypertension} onChange={(e) => setHypertension(e.target.checked)} /> Hypertension</label>
                        </div>
                    </div>
                )}

                <button type="submit" disabled={loading}>{loading ? 'Processing...' : (isLoginMode ? 'Login' : 'Sign Up')}</button>
                <a href="#" id="mode-toggle" onClick={toggleMode}>
                    {isLoginMode ? "Don't have an account? Sign Up" : 'Already have an account? Login'}
                </a>
            </form>
        </div>
    );
};

export default Auth;
