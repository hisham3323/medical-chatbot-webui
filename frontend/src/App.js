import React, { useState } from 'react';
import Auth from './Auth';
import Chat from './Chat';
import './App.css';

function App() {
    const [user, setUser] = useState(null);

    const loginHandler = (userId) => {
        setUser(userId);
    };

    return (
        <div className="App">
            {!user ? (
                <Auth onLogin={loginHandler} />
            ) : (
                <Chat userId={user} />
            )}
        </div>
    );
}

export default App;
