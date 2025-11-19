import React, { useState } from 'react';
import { createClient } from '@supabase/supabase-js';

const supabaseUrl = process.env.REACT_APP_SUPABASE_URL;
const supabaseAnonKey = process.env.REACT_APP_SUPABASE_ANON_KEY;
const supabase = createClient(supabaseUrl, supabaseAnonKey);

const Auth = ({ onLogin }) => {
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
    const [loading, setLoading] = useState(false);

    const switchModeHandler = () => {
        setIsLoginMode((prevMode) => !prevMode);
    };

    const submitHandler = async (event) => {
        event.preventDefault();
        setLoading(true);

        if (isLoginMode) {
            const { data, error } = await supabase.auth.signInWithPassword({
                email: email,
                password: password,
            });
            if (error) {
                alert('Login failed: ' + error.message);
            } else if (data.user) {
                onLogin(data.user.id);
            }
        } else {
            try {
                const conditionsList = conditions.split(',').map(s => s.trim()).filter(s => s);
                const response = await fetch('http://127.0.0.1:5000/signup', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({
                        email: email,
                        password: password,
                        name: name,
                        age: parseInt(age) || null,
                        gender: gender || null,
                        weight: parseFloat(weight) || null,
                        height: parseFloat(height) || null,
                        diabetes: diabetes,
                        hypertension: hypertension,
                        conditions: conditionsList
                    })
                });
                const result = await response.json();
                if (!response.ok) { throw new Error(result.detail || 'Signup failed.'); }
                alert(result.message);
                setIsLoginMode(true);
            } catch (error) {
                alert('Signup Error: ' + error.message);
            }
        }

        setLoading(false);
    };

    return (
        <div id="auth-container">
            <h2 id="auth-title">{isLoginMode ? 'Medical Assistant Login' : 'Create an Account'}</h2>
            <form id="auth-form" className="auth-form" onSubmit={submitHandler}>
                <input type="email" id="email" placeholder="Email" required value={email} onChange={(e) => setEmail(e.target.value)} />
                <input type="password" id="password" placeholder="Password" required value={password} onChange={(e) => setPassword(e.target.value)} />

                {!isLoginMode && (
                    <div id="medical-fields">
                        <input type="text" id="name" placeholder="Full Name" value={name} onChange={(e) => setName(e.target.value)} />
                        <div className="split-row">
                            <input type="number" id="age" placeholder="Age" value={age} onChange={(e) => setAge(e.target.value)} />
                            <input type="text" id="gender" placeholder="Gender" value={gender} onChange={(e) => setGender(e.target.value)} />
                        </div>
                        <div className="split-row">
                            <input type="number" id="weight" placeholder="Weight (kg)" value={weight} onChange={(e) => setWeight(e.target.value)} />
                            <input type="number" id="height" placeholder="Height (cm)" value={height} onChange={(e) => setHeight(e.target.value)} />
                        </div>
                        <input type="text" id="conditions" placeholder="Current symptoms (comma-separated)" value={conditions} onChange={(e) => setConditions(e.target.value)} />
                        <div className="checkbox-group">
                            <label><input type="checkbox" id="diabetes" checked={diabetes} onChange={(e) => setDiabetes(e.target.checked)} /> Diabetes</label>
                            <label><input type="checkbox" id="hypertension" checked={hypertension} onChange={(e) => setHypertension(e.target.checked)} /> Hypertension</label>
                        </div>
                    </div>
                )}

                <button type="submit" id="auth-button" disabled={loading}>{loading ? 'Processing...' : isLoginMode ? 'Login' : 'Sign Up'}</button>
                <a href="#" id="mode-toggle" onClick={switchModeHandler}>
                    {isLoginMode ? "Don't have an account? Sign Up" : 'Already have an account? Login'}
                </a>
            </form>
        </div>
    );
};

export default Auth;
