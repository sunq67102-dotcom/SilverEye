package com.silvereye.app

import android.app.Application
import com.silvereye.app.config.AppSettingsRepository
import com.silvereye.app.engine.FullPipelineCoordinator

class SilverEyeApplication : Application() {
    lateinit var settingsRepo: AppSettingsRepository
        private set
    lateinit var coordinator: FullPipelineCoordinator
        private set

    override fun onCreate() {
        super.onCreate()
        settingsRepo = AppSettingsRepository(this)
        coordinator = FullPipelineCoordinator(this, settingsRepo)
    }
}
