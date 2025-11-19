import { createClient } from '@supabase/supabase-js';

const supabaseUrl = 'https://hsniboswprhxvvbbejok.supabase.co';
const supabaseAnonKey = 'eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJpc3MiOiJzdXBhYmFzZSIsInJlZiI6Imhzbmlib3N3cHJoeHZ2YmJlam9rIiwicm9sZSI6ImFub24iLCJpYXQiOjE3NTU5OTg4MDgsImV4cCI6MjA3MTU3NDgwOH0.Cg2pB6udSPvAn9w05IifOn_XRr06HEBSgyLgSPFPyDo';

export const supabase = createClient(supabaseUrl, supabaseAnonKey);
