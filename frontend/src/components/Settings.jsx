import React, { useState } from 'react';
import { 
  Cog6ToothIcon,
  BellIcon,
  ShieldCheckIcon,
  AdjustmentsHorizontalIcon,
  EnvelopeIcon,
  DevicePhoneMobileIcon,
  EyeIcon,
  EyeSlashIcon,
  CheckCircleIcon,
  ArrowPathIcon,
  ExclamationTriangleIcon,
  InformationCircleIcon
} from '@heroicons/react/24/outline';

const Settings = () => {
  const [settings, setSettings] = useState({
    // Detection Settings
    sensitivity: 0.7,
    autoRetrain: true,
    anomalyThreshold: 0.5,
    
    // Notification Settings
    emailNotifications: true,
    pushNotifications: true,
    smsNotifications: false,
    weeklyReports: true,
    anomalyAlerts: true,
    systemUpdates: false,
    
    // Privacy Settings
    dataSharing: false,
    analyticsTracking: true,
    personalizedInsights: true,
    thirdPartyAccess: false,
    
    // Security Settings
    twoFactorAuth: false,
    sessionTimeout: 30,
    loginAlerts: true,
    dataRetention: 365
  });

  const [hasChanges, setHasChanges] = useState(false);
  const [showResetConfirm, setShowResetConfirm] = useState(false);

  const handleSensitivityChange = (value) => {
    setSettings(prev => ({ ...prev, sensitivity: parseFloat(value) }));
    setHasChanges(true);
  };

  const handleThresholdChange = (value) => {
    setSettings(prev => ({ ...prev, anomalyThreshold: parseFloat(value) }));
    setHasChanges(true);
  };

  const handleToggle = (key) => {
    setSettings(prev => ({ ...prev, [key]: !prev[key] }));
    setHasChanges(true);
  };

  const handleSessionTimeoutChange = (value) => {
    setSettings(prev => ({ ...prev, sessionTimeout: parseInt(value) }));
    setHasChanges(true);
  };

  const handleDataRetentionChange = (value) => {
    setSettings(prev => ({ ...prev, dataRetention: parseInt(value) }));
    setHasChanges(true);
  };

  const handleSave = () => {
    // Here you would typically make an API call to save settings
    console.log('Saving settings:', settings);
    setHasChanges(false);
    alert('Settings saved successfully!');
  };

  const handleReset = () => {
    setSettings({
      sensitivity: 0.7,
      autoRetrain: true,
      anomalyThreshold: 0.5,
      emailNotifications: true,
      pushNotifications: true,
      smsNotifications: false,
      weeklyReports: true,
      anomalyAlerts: true,
      systemUpdates: false,
      dataSharing: false,
      analyticsTracking: true,
      personalizedInsights: true,
      thirdPartyAccess: false,
      twoFactorAuth: false,
      sessionTimeout: 30,
      loginAlerts: true,
      dataRetention: 365
    });
    setHasChanges(false);
    setShowResetConfirm(false);
    alert('Settings reset to default values!');
  };

  const getSensitivityLabel = (value) => {
    if (value <= 0.3) return 'Low - Fewer alerts, may miss some anomalies';
    if (value <= 0.7) return 'Medium - Balanced detection';
    return 'High - More alerts, may include false positives';
  };

  const getThresholdLabel = (value) => {
    if (value <= 0.3) return 'Conservative - Only high-confidence anomalies';
    if (value <= 0.7) return 'Balanced - Good balance of accuracy';
    return 'Aggressive - More anomalies flagged';
  };

  return (
    <div className="p-6">
      {/* Header */}
      <div className="mb-6">
        <h1 className="text-2xl font-bold text-gray-900">Settings</h1>
        <p className="text-gray-600 mt-1">Customize your AI Finance Analyzer experience</p>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
        {/* Detection Settings */}
        <div className="bg-white rounded-xl shadow-lg border border-gray-200 p-6">
          <div className="flex items-center mb-4">
            <AdjustmentsHorizontalIcon className="h-5 w-5 text-blue-600 mr-2" />
            <h2 className="text-lg font-semibold text-gray-900">Detection Settings</h2>
          </div>
          
          <div className="space-y-6">
            {/* Sensitivity Slider */}
            <div>
              <label className="block text-sm font-medium text-gray-700 mb-2">
                Detection Sensitivity: {Math.round(settings.sensitivity * 100)}%
              </label>
              <input
                type="range"
                min="0"
                max="1"
                step="0.1"
                value={settings.sensitivity}
                onChange={(e) => handleSensitivityChange(e.target.value)}
                className="w-full h-2 bg-gray-200 rounded-lg appearance-none cursor-pointer slider"
              />
              <p className="text-xs text-gray-500 mt-1">
                {getSensitivityLabel(settings.sensitivity)}
              </p>
            </div>

            {/* Anomaly Threshold */}
            <div>
              <label className="block text-sm font-medium text-gray-700 mb-2">
                Anomaly Threshold: {Math.round(settings.anomalyThreshold * 100)}%
              </label>
              <input
                type="range"
                min="0"
                max="1"
                step="0.1"
                value={settings.anomalyThreshold}
                onChange={(e) => handleThresholdChange(e.target.value)}
                className="w-full h-2 bg-gray-200 rounded-lg appearance-none cursor-pointer slider"
              />
              <p className="text-xs text-gray-500 mt-1">
                {getThresholdLabel(settings.anomalyThreshold)}
              </p>
            </div>

            {/* Auto Retrain */}
            <div className="flex items-center justify-between">
              <div>
                <label className="text-sm font-medium text-gray-700">Auto Retrain Model</label>
                <p className="text-xs text-gray-500">Automatically retrain with new feedback</p>
              </div>
              <button
                onClick={() => handleToggle('autoRetrain')}
                className={`relative inline-flex h-6 w-11 items-center rounded-full transition-colors ${
                  settings.autoRetrain ? 'bg-blue-600' : 'bg-gray-200'
                }`}
              >
                <span
                  className={`inline-block h-4 w-4 transform rounded-full bg-white transition-transform ${
                    settings.autoRetrain ? 'translate-x-6' : 'translate-x-1'
                  }`}
                />
              </button>
            </div>
          </div>
        </div>

        {/* Notification Settings */}
        <div className="bg-white rounded-xl shadow-lg border border-gray-200 p-6">
          <div className="flex items-center mb-4">
            <BellIcon className="h-5 w-5 text-green-600 mr-2" />
            <h2 className="text-lg font-semibold text-gray-900">Notifications</h2>
          </div>
          
          <div className="space-y-4">
            {/* Email Notifications */}
            <div className="flex items-center justify-between">
              <div className="flex items-center">
                <EnvelopeIcon className="h-4 w-4 text-gray-400 mr-2" />
                <span className="text-sm font-medium text-gray-700">Email Notifications</span>
              </div>
              <button
                onClick={() => handleToggle('emailNotifications')}
                className={`relative inline-flex h-6 w-11 items-center rounded-full transition-colors ${
                  settings.emailNotifications ? 'bg-blue-600' : 'bg-gray-200'
                }`}
              >
                <span
                  className={`inline-block h-4 w-4 transform rounded-full bg-white transition-transform ${
                    settings.emailNotifications ? 'translate-x-6' : 'translate-x-1'
                  }`}
                />
              </button>
            </div>

            {/* Push Notifications */}
            <div className="flex items-center justify-between">
              <div className="flex items-center">
                <DevicePhoneMobileIcon className="h-4 w-4 text-gray-400 mr-2" />
                <span className="text-sm font-medium text-gray-700">Push Notifications</span>
              </div>
              <button
                onClick={() => handleToggle('pushNotifications')}
                className={`relative inline-flex h-6 w-11 items-center rounded-full transition-colors ${
                  settings.pushNotifications ? 'bg-blue-600' : 'bg-gray-200'
                }`}
              >
                <span
                  className={`inline-block h-4 w-4 transform rounded-full bg-white transition-transform ${
                    settings.pushNotifications ? 'translate-x-6' : 'translate-x-1'
                  }`}
                />
              </button>
            </div>

            {/* SMS Notifications */}
            <div className="flex items-center justify-between">
              <div className="flex items-center">
                <DevicePhoneMobileIcon className="h-4 w-4 text-gray-400 mr-2" />
                <span className="text-sm font-medium text-gray-700">SMS Notifications</span>
              </div>
              <button
                onClick={() => handleToggle('smsNotifications')}
                className={`relative inline-flex h-6 w-11 items-center rounded-full transition-colors ${
                  settings.smsNotifications ? 'bg-blue-600' : 'bg-gray-200'
                }`}
              >
                <span
                  className={`inline-block h-4 w-4 transform rounded-full bg-white transition-transform ${
                    settings.smsNotifications ? 'translate-x-6' : 'translate-x-1'
                  }`}
                />
              </button>
            </div>

            {/* Weekly Reports */}
            <div className="flex items-center justify-between">
              <div>
                <span className="text-sm font-medium text-gray-700">Weekly Reports</span>
                <p className="text-xs text-gray-500">Receive weekly spending summaries</p>
              </div>
              <button
                onClick={() => handleToggle('weeklyReports')}
                className={`relative inline-flex h-6 w-11 items-center rounded-full transition-colors ${
                  settings.weeklyReports ? 'bg-blue-600' : 'bg-gray-200'
                }`}
              >
                <span
                  className={`inline-block h-4 w-4 transform rounded-full bg-white transition-transform ${
                    settings.weeklyReports ? 'translate-x-6' : 'translate-x-1'
                  }`}
                />
              </button>
            </div>

            {/* Anomaly Alerts */}
            <div className="flex items-center justify-between">
              <div>
                <span className="text-sm font-medium text-gray-700">Anomaly Alerts</span>
                <p className="text-xs text-gray-500">Get notified of detected anomalies</p>
              </div>
              <button
                onClick={() => handleToggle('anomalyAlerts')}
                className={`relative inline-flex h-6 w-11 items-center rounded-full transition-colors ${
                  settings.anomalyAlerts ? 'bg-blue-600' : 'bg-gray-200'
                }`}
              >
                <span
                  className={`inline-block h-4 w-4 transform rounded-full bg-white transition-transform ${
                    settings.anomalyAlerts ? 'translate-x-6' : 'translate-x-1'
                  }`}
                />
              </button>
            </div>
          </div>
        </div>

        {/* Privacy & Security Settings */}
        <div className="bg-white rounded-xl shadow-lg border border-gray-200 p-6">
          <div className="flex items-center mb-4">
            <ShieldCheckIcon className="h-5 w-5 text-purple-600 mr-2" />
            <h2 className="text-lg font-semibold text-gray-900">Privacy & Security</h2>
          </div>
          
          <div className="space-y-4">
            {/* Data Sharing */}
            <div className="flex items-center justify-between">
              <div>
                <span className="text-sm font-medium text-gray-700">Data Sharing</span>
                <p className="text-xs text-gray-500">Share anonymized data for research</p>
              </div>
              <button
                onClick={() => handleToggle('dataSharing')}
                className={`relative inline-flex h-6 w-11 items-center rounded-full transition-colors ${
                  settings.dataSharing ? 'bg-blue-600' : 'bg-gray-200'
                }`}
              >
                <span
                  className={`inline-block h-4 w-4 transform rounded-full bg-white transition-transform ${
                    settings.dataSharing ? 'translate-x-6' : 'translate-x-1'
                  }`}
                />
              </button>
            </div>

            {/* Analytics Tracking */}
            <div className="flex items-center justify-between">
              <div>
                <span className="text-sm font-medium text-gray-700">Analytics Tracking</span>
                <p className="text-xs text-gray-500">Help improve the service</p>
              </div>
              <button
                onClick={() => handleToggle('analyticsTracking')}
                className={`relative inline-flex h-6 w-11 items-center rounded-full transition-colors ${
                  settings.analyticsTracking ? 'bg-blue-600' : 'bg-gray-200'
                }`}
              >
                <span
                  className={`inline-block h-4 w-4 transform rounded-full bg-white transition-transform ${
                    settings.analyticsTracking ? 'translate-x-6' : 'translate-x-1'
                  }`}
                />
              </button>
            </div>

            {/* Personalized Insights */}
            <div className="flex items-center justify-between">
              <div>
                <span className="text-sm font-medium text-gray-700">Personalized Insights</span>
                <p className="text-xs text-gray-500">AI-powered financial recommendations</p>
              </div>
              <button
                onClick={() => handleToggle('personalizedInsights')}
                className={`relative inline-flex h-6 w-11 items-center rounded-full transition-colors ${
                  settings.personalizedInsights ? 'bg-blue-600' : 'bg-gray-200'
                }`}
              >
                <span
                  className={`inline-block h-4 w-4 transform rounded-full bg-white transition-transform ${
                    settings.personalizedInsights ? 'translate-x-6' : 'translate-x-1'
                  }`}
                />
              </button>
            </div>

            {/* Two-Factor Authentication */}
            <div className="flex items-center justify-between">
              <div>
                <span className="text-sm font-medium text-gray-700">Two-Factor Authentication</span>
                <p className="text-xs text-gray-500">Enhanced account security</p>
              </div>
              <button
                onClick={() => handleToggle('twoFactorAuth')}
                className={`relative inline-flex h-6 w-11 items-center rounded-full transition-colors ${
                  settings.twoFactorAuth ? 'bg-blue-600' : 'bg-gray-200'
                }`}
              >
                <span
                  className={`inline-block h-4 w-4 transform rounded-full bg-white transition-transform ${
                    settings.twoFactorAuth ? 'translate-x-6' : 'translate-x-1'
                  }`}
                />
              </button>
            </div>

            {/* Session Timeout */}
            <div>
              <label className="block text-sm font-medium text-gray-700 mb-2">
                Session Timeout: {settings.sessionTimeout} minutes
              </label>
              <input
                type="range"
                min="5"
                max="120"
                step="5"
                value={settings.sessionTimeout}
                onChange={(e) => handleSessionTimeoutChange(e.target.value)}
                className="w-full h-2 bg-gray-200 rounded-lg appearance-none cursor-pointer slider"
              />
            </div>

            {/* Data Retention */}
            <div>
              <label className="block text-sm font-medium text-gray-700 mb-2">
                Data Retention: {settings.dataRetention} days
              </label>
              <input
                type="range"
                min="30"
                max="1095"
                step="30"
                value={settings.dataRetention}
                onChange={(e) => handleDataRetentionChange(e.target.value)}
                className="w-full h-2 bg-gray-200 rounded-lg appearance-none cursor-pointer slider"
              />
            </div>
          </div>
        </div>
      </div>

      {/* Action Buttons */}
      <div className="mt-8 flex items-center justify-between">
        <div className="flex items-center space-x-4">
          {hasChanges && (
            <div className="flex items-center text-sm text-amber-600">
              <ExclamationTriangleIcon className="h-4 w-4 mr-1" />
              You have unsaved changes
            </div>
          )}
        </div>
        
        <div className="flex items-center space-x-4">
          <button
            onClick={() => setShowResetConfirm(true)}
            className="flex items-center px-4 py-2 text-sm font-medium text-gray-700 bg-gray-100 hover:bg-gray-200 rounded-lg transition-colors"
          >
            <ArrowPathIcon className="h-4 w-4 mr-2" />
            Reset
          </button>
          
          <button
            onClick={handleSave}
            disabled={!hasChanges}
            className={`flex items-center px-6 py-2 text-sm font-medium rounded-lg transition-colors ${
              hasChanges
                ? 'bg-blue-600 text-white hover:bg-blue-700'
                : 'bg-gray-300 text-gray-500 cursor-not-allowed'
            }`}
          >
            <CheckCircleIcon className="h-4 w-4 mr-2" />
            Save Changes
          </button>
        </div>
      </div>

      {/* Reset Confirmation Modal */}
      {showResetConfirm && (
        <div className="fixed inset-0 z-50 overflow-y-auto">
          <div className="flex items-center justify-center min-h-screen pt-4 px-4 pb-20 text-center sm:block sm:p-0">
            <div className="fixed inset-0 bg-gray-500 bg-opacity-75 transition-opacity" onClick={() => setShowResetConfirm(false)}></div>
            
            <div className="inline-block align-bottom bg-white rounded-lg text-left overflow-hidden shadow-xl transform transition-all sm:my-8 sm:align-middle sm:max-w-lg sm:w-full">
              <div className="bg-white px-4 pt-5 pb-4 sm:p-6 sm:pb-4">
                <div className="sm:flex sm:items-start">
                  <div className="mx-auto flex-shrink-0 flex items-center justify-center h-12 w-12 rounded-full bg-red-100 sm:mx-0 sm:h-10 sm:w-10">
                    <ExclamationTriangleIcon className="h-6 w-6 text-red-600" />
                  </div>
                  <div className="mt-3 text-center sm:mt-0 sm:ml-4 sm:text-left">
                    <h3 className="text-lg leading-6 font-medium text-gray-900">
                      Reset Settings
                    </h3>
                    <div className="mt-2">
                      <p className="text-sm text-gray-500">
                        Are you sure you want to reset all settings to their default values? This action cannot be undone.
                      </p>
                    </div>
                  </div>
                </div>
              </div>
              
              <div className="bg-gray-50 px-4 py-3 sm:px-6 sm:flex sm:flex-row-reverse">
                <button
                  onClick={handleReset}
                  className="w-full inline-flex justify-center rounded-md border border-transparent shadow-sm px-4 py-2 bg-red-600 text-base font-medium text-white hover:bg-red-700 focus:outline-none focus:ring-2 focus:ring-offset-2 focus:ring-red-500 sm:ml-3 sm:w-auto sm:text-sm"
                >
                  Reset Settings
                </button>
                <button
                  onClick={() => setShowResetConfirm(false)}
                  className="mt-3 w-full inline-flex justify-center rounded-md border border-gray-300 shadow-sm px-4 py-2 bg-white text-base font-medium text-gray-700 hover:bg-gray-50 focus:outline-none focus:ring-2 focus:ring-offset-2 focus:ring-indigo-500 sm:mt-0 sm:ml-3 sm:w-auto sm:text-sm"
                >
                  Cancel
                </button>
              </div>
            </div>
          </div>
        </div>
      )}

      {/* Information Panel */}
      <div className="mt-8 bg-blue-50 rounded-xl p-6">
        <div className="flex items-start">
          <InformationCircleIcon className="h-5 w-5 text-blue-600 mr-3 mt-0.5" />
          <div>
            <h3 className="text-sm font-medium text-blue-900">Settings Information</h3>
            <div className="mt-2 text-sm text-blue-800">
              <ul className="list-disc list-inside space-y-1">
                <li>Detection sensitivity affects how many transactions are flagged as anomalies</li>
                <li>Higher sensitivity means more alerts but may include false positives</li>
                <li>Notification preferences control how you receive alerts and updates</li>
                <li>Privacy settings determine how your data is used and shared</li>
                <li>Changes are saved automatically when you click "Save Changes"</li>
              </ul>
            </div>
          </div>
        </div>
      </div>
    </div>
  );
};

export default Settings;
